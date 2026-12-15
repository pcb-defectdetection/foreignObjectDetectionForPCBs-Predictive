"""Shared library for Scientific Reports Round-2 revision experiments.

Single source of truth embedded into NB00-NB08.
All tuning/selection functions accept ONLY internal validation predictions to
enforce strict separation from the held-out test_2051 partition.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import stats as scipy_stats

def _get_coco():
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        return COCO, COCOeval, "pycocotools"
    except ImportError:
        from faster_coco_eval import COCO, COCOeval
        return COCO, COCOeval, "faster_coco_eval"


def _get_eb():
    from ensemble_boxes import nms as eb_nms
    from ensemble_boxes import soft_nms as eb_soft_nms
    from ensemble_boxes import weighted_boxes_fusion as eb_wbf
    return eb_nms, eb_soft_nms, eb_wbf

CLASS_NAMES: Dict[int, str] = {
    0: "SH", 1: "SP", 2: "SC", 3: "OP", 4: "MB",
    5: "HB", 6: "CS", 7: "CFO", 8: "BMFO",
}
CLASS_FULL_NAMES: Dict[int, str] = {
    0: "Short Circuit", 1: "Spur", 2: "Spurious Copper", 3: "Open Circuit",
    4: "Mouse Bite", 5: "Hole Breakout", 6: "Conductor Scratch",
    7: "Conductor Foreign Object", 8: "Base Material Foreign Object",
}
SCALE_GROUPS: Dict[int, str] = {
    0: "Meso", 1: "Micro", 2: "Meso", 3: "Meso", 4: "Micro",
    5: "Macro", 6: "Macro", 7: "Meso", 8: "Micro",
}
SCALE_BOUNDS = {"micro": (0.0, 0.005), "meso": (0.005, 0.03), "macro": (0.03, 1e9)}

# Deterministic 1,208-image internal validation split carved from official train (8,208).
IVAL_STEMS: Tuple[str, ...] = (
    '0003759', '0019339', '0032400', '0061883', '0061956', '0061968', '0062767', '0063052', '0063056', '0063158', '0065597', '0065899',
    '0065947', '0065964', '0066080', '0066268', '0066274', '0067335', '0067625', '0067885', '0067918', '0068072', '0068168', '0068177',
    '0069368', '0069423', '0069490', '0071606', '0074960', '0074976', '0075047', '0075061', '0075084', '0080201', '0080323', '0080373',
    '0080748', '0080839', '0080865', '0083018', '0088846', '0093085', '0100378', '0100379', '0100383', '0102043', '0104599', '0105586',
    '0105709', '0106117', '0106129', '0106165', '0107395', '0107421', '0107536', '0107786', '0108234', '0108870', '0145791', '0145794',
    '0224274', '0224276', '0273888', '0335552', '0335581', '0338934', '0341968', '0343651', '0344995', '0346284', '0348101', '0355357',
    '0370582', '0370830', '0372911', '0373317', '0373560', '0373601', '0373621', '0373725', '0373816', '0373876', '0373951', '0374670',
    '0374967', '0375299', '0375523', '0375531', '0375543', '0375763', '0375795', '0375799', '0375911', '0375958', '0376495', '0377434',
    '0377447', '0377508', '0377830', '0378574', '0382781', '0386036', '0386414', '0390929', '0391229', '0391792', '0391838', '0391855',
    '0391960', '0392410', '0392581', '0392590', '03947', '0394937', '0395903', '0396157', '0396177', '0396575', '0397712', '0398670',
    '0401855', '0404220', '0410663', '0416260', '0416268', '0416512', '0418215', '0419146', '0419554', '0422781', '0422842', '0422882',
    '0427908', '0428681', '0428867', '0431527', '0432074', '0432245', '0432291', '0457600', '1007_data', '1045_data', '1083_data', '1160_data',
    '1211_data', '1288_data', '1328_data', '1331_data', '1346_data', '2370_data', '2374_data', '40904', '913_data', '949_data', '979_data', '985_data',
    'E_000909', 'E_000910', 'E_001453', 'E_001455', 'E_001479', 'E_001483', 'E_001487', 'E_003198', 'E_003211', 'E_003309', 'E_003326', 'E_003357',
    'E_003365', 'E_003372', 'E_003374', 'E_003397', 'E_003401', 'E_003433', 'E_003439', 'E_003452', 'E_003457', 'E_003458', 'E_003460', 'E_003463',
    'E_003471', 'E_003472', 'E_003473', 'E_003491', 'E_003499', 'E_003507', 'E_003514', 'E_003546', 'E_003552', 'E_003575', 'E_003579', 'E_003581',
    'E_003603', 'E_003609', 'E_003625', 'E_003632', 'E_003642', 'E_003654', 'E_003663', 'E_003805', 'E_003840', 'E_003862', 'E_003945', 'E_004171',
    'E_004286', 'E_004333', 'E_004382', 'E_006158', 'E_010396', 'E_010417', 'S_10001422', 'S_10001636', 'S_10001801', 'S_10003080', 'S_10003823', 'S_10004055',
    'S_10004784', 'S_10004999', 'S_10005080', 'S_10005181', 'S_10005205', 'S_10007295', 'S_10007480', 'S_10008595', 'S_10009094', 'S_10010511', 'S_10011868', 'S_10011930',
    'S_10013759', 'S_10014226', 'S_10014249', 'S_10014367', 'S_10014369', 'S_10014381', 'S_10014451', 'S_10014452', 'S_10014590', 'S_10014794', 'S_10015021', 'S_10015162',
    'S_10015231', 'S_10026888', 'S_10030961', 'S_10032200', 'S_10037469', 'S_10054218', 'S_10058239', 'S_10059391', 'S_10059534', 'S_10059767', 'S_10061431', 'S_10067452',
    'S_10068081', 'S_10068406', 'S_10086330', 'S_10088828', 'S_10096434', 'S_10096808', 'S_10096981', 'S_10097010', 'S_10098180', 'S_10099059', 'S_10101241', 'S_10104002',
    'S_10105039', 'S_10105107', 'S_10105908', 'S_10106774', 'S_10106784', 'S_10106798', 'S_10106800', 'S_10106838', 'S_10107144', 'S_10107225', 'S_10107346', 'S_10108142',
    'S_10115246', 'S_10137111', 'S_10137810', 'S_10149722', 'S_10152789', 'S_10157087', 'S_10157092', 'S_10157397', 'S_10157662', 'S_10166506', 'S_10181979', 'S_10193482',
    'S_10197747', 'S_10213480', 'S_10214208', 'S_10214419', 'S_10215873', 'S_10216665', 'S_10221024', 'S_10221968', 'S_10224035', 'S_10224583', 'S_10225095', 'S_10229313',
    'S_10230834', 'S_10233850', 'S_10236900', 'S_10238007', 'S_10253605', 'S_10254693', 'S_10256557', 'S_10274980', 'S_10275671', 'S_10277289', 'S_10277918', 'S_10277986',
    'S_10278269', 'S_10278285', 'S_10278330', 'S_10279448', 'S_10279598', 'S_10279609', 'S_10279865', 'S_10282711', 'S_10282746', 'S_10283651', 'S_10284899', 'S_10292442',
    'S_10295062', 'S_10297399', 'S_10299593', 'S_10301595', 'S_10304507', 'S_10304669', 'S_10306708', 'S_10306727', 'S_10307173', 'S_10307202', 'S_10308540', 'S_10309273',
    'S_10309671', 'S_10310142', 'S_10310149', 'S_10310513', 'S_10310519', 'S_10310620', 'S_10310655', 'S_10310666', 'S_10310833', 'S_10311810', 'S_10311860', 'S_10311901',
    'S_10312978', 'S_10313261', 'S_10313380', 'S_10315635', 'S_10316201', 'S_10316821', 'S_10317099', 'S_10329934', 'S_10329964', 'S_10330012', 'S_10330851', 'S_10330991',
    'S_10331059', 'S_10331194', 'S_10331386', 'S_10337534', 'S_10337870', 'S_10339437', 'S_10339536', 'S_10339875', 'S_10339891', 'S_10340619', 'S_10340720', 'S_10340756',
    'S_10341049', 'S_10347035', 'S_10347070', 'S_10365902', 'S_10369715', 'S_10369743', 'S_10369789', 'S_10369809', 'S_10370006', 'S_10376204', 'S_10376205', 'S_10376284',
    'S_10376309', 'S_10376371', 'S_10376564', 'S_10376816', 'S_10376917', 'S_10377096', 'S_10377249', 'S_10377545', 'S_10377855', 'S_10378000', 'S_10378112', 'S_10378119',
    'S_10379319', 'S_10379322', 'S_10379333', 'S_10379367', 'S_10383747', 'S_10383752', 'S_10388951', 'S_10388953', 'S_10389922', 'S_10389983', 'S_10392298', 'S_10392586',
    'S_10392700', 'S_10416752', 'S_10416759', 'S_10416768', 'S_10416808', 'S_10416818', 'S_10428840', 'S_10428869', 'S_10428870', 'S_10428876', 'S_10428880', 'S_10428883',
    'S_10428892', 'S_10428898', 'S_10428903', 'S_10428904', 'S_10433101', 'S_10433162', 'S_10436091', 'S_10466317', 'S_10469185', 'S_10469223', 'S_10476342', 'S_10476343',
    'S_10477169', 'S_11001624', 'S_11001682', 'S_11004774', 'S_11004780', 'S_11004859', 'S_11006632', 'S_11006634', 'S_11007607', 'S_11008865', 'S_11014907', 'S_11016577',
    'S_11018594', 'S_11020623', 'S_11023520', 'S_11023571', 'S_11023855', 'S_11024618', 'S_11025026', 'S_11029730', 'S_11030598', 'S_11030806', 'S_11030889', 'S_11031615',
    'S_11032298', 'S_11032438', 'S_11032600', 'S_11033388', 'S_11033390', 'S_11033493', 'S_11033599', 'S_11033605', 'S_11033932', 'S_11034500', 'S_11034965', 'S_11035219',
    'S_11036378', 'S_11040863', 'S_11041319', 'S_11041331', 'S_11042446', 'S_11043923', 'S_11043932', 'S_11043954', 'S_11044786', 'S_11044933', 'S_11047478', 'S_11047636',
    'S_11047645', 'S_11048187', 'S_11048205', 'S_11048210', 'S_11048216', 'S_11048293', 'S_11048438', 'S_11049395', 'S_11049443', 'S_11049494', 'S_11049507', 'S_11049790',
    'S_11049817', 'S_11049851', 'S_11050460', 'S_11064311', 'S_11065493', 'S_11065951', 'S_11066105', 'S_11066140', 'S_11066240', 'S_11066270', 'S_11066298', 'S_11066309',
    'S_11066533', 'S_11067427', 'S_11067594', 'S_11067600', 'S_11067624', 'S_11067656', 'S_11068459', 'S_11073312', 'S_11073315', 'S_11073351', 'S_11073365', 'S_11074092',
    'S_11074130', 'S_11076656', 'S_11080322', 'S_11080391', 'S_11080549', 'S_11080707', 'S_11080848', 'S_11081075', 'S_11081139', 'S_11082646', 'S_11082741', 'S_11082756',
    'S_11082794', 'S_11082820', 'S_11082913', 'S_11082982', 'S_11083258', 'S_11083326', 'S_11083610', 'S_11083628', 'S_11083689', 'S_11083754', 'S_11083878', 'S_11083897',
    'S_11085011', 'S_11085017', 'S_11085021', 'S_11085137', 'S_11086295', 'S_11086306', 'S_11087606', 'S_11088812', 'S_11103814', 'S_11103855', 'S_11112304', 'S_11124660',
    'S_11137759', 'S_11144019', 'S_11144280', 'S_11146487', 'S_11147536', 'S_11147538', 'S_11147718', 'S_11151738', 'S_11153172', 'S_11153773', 'S_11153784', 'S_11155136',
    'S_11155246', 'S_11155415', 'S_11155501', 'S_11158110', 'S_11158242', 'S_11159430', 'S_11174676', 'S_11176846', 'S_11179914', 'S_11180461', 'S_11180466', 'S_11186252',
    'S_11186253', 'S_11189975', 'S_11190746', 'S_11190926', 'S_11195409', 'S_11197457', 'S_11201130', 'S_11205482', 'S_11215327', 'S_11222282', 'S_11222820', 'S_11232393',
    'S_11235377', 'S_11236249', 'S_11300917', 'S_11348021', 'S_11350195', 'S_11351355', 'S_11372643', 'S_11375224', 'S_11379023', 'S_11384875', 'S_11390752', 'S_11406562',
    'S_11461602', 'S_11462211', 'S_11462214', 'S_11462533', 'S_11462538', 'S_11462542', 'S_11462562', 'S_11462571', 'S_11462577', 'S_11462591', 'S_11462621', 'S_11462625',
    'S_11462626', 'S_11462660', 'S_11462707', 'S_11462715', 'S_11462723', 'S_11462724', 'S_11462728', 'S_11462738', 'S_11462742', 'S_11462750', 'S_11462760', 'S_11462783',
    'S_11462806', 'S_11462835', 'S_11462837', 'S_11462858', 'S_11462860', 'S_11462893', 'S_11462897', 'S_11462916', 'S_11462925', 'S_11462951', 'S_11462954', 'S_11462973',
    'S_11462975', 'S_11462976', 'S_11463005', 'S_11463034', 'S_11463060', 'S_11463088', 'S_11463110', 'S_11463123', 'S_11463125', 'S_11463136', 'S_11463153', 'S_11463182',
    'S_11463208', 'S_11463209', 'S_11463215', 'S_11463231', 'S_11463239', 'S_11463262', 'S_11463264', 'S_11463268', 'S_11463278', 'S_11463281', 'S_11463286', 'S_11463342',
    'S_11463421', 'S_11463434', 'S_11463445', 'S_11463471', 'S_11463493', 'S_11463498', 'S_11463510', 'S_11463527', 'S_11463538', 'S_11463540', 'S_11463626', 'S_11464214',
    'S_11474377', 'S_11504680', 'S_11504682', 'S_11504691', 'S_11504692', 'S_11504730', 'S_11504732', 'S_11504773', 'S_11504961', 'S_11533410', 'S_11534063', 'S_11580881',
    'S_11625828', 'S_11625867', 'S_11625939', 'S_11625951', 'S_11625987', 'S_11626232', 'S_11626375', 'S_11626381', 'S_11626454', 'S_11626565', 'S_11626581', 'S_11631644',
    'S_11631723', 'S_11652464', 'S_11652683', 'S_11737071', 'S_11750668', 'S_11757798', 'S_11758006', 'S_11758417', 'S_11759582', 'S_11759764', 'S_11760871', 'S_11761024',
    'S_11761102', 'S_11761403', 'S_11762131', 'S_11763899', 'S_11764003', 'S_11766402', 'S_11768065', 'S_11768152', 'S_11768167', 'S_11769442', 'S_11769491', 'S_11769541',
    'S_11769608', 'S_11769614', 'S_11833211', 'S_11833218', 'S_11833224', 'S_11833237', 'S_11833251', 'S_11833252', 'S_11833256', 'S_11833464', 'S_11833592', 'S_11833602',
    'S_11833619', 'S_11833627', 'S_11833633', 'S_11833638', 'S_11833647', 'S_11833651', 'S_11833656', 'S_11833658', 'S_11833666', 'S_11833669', 'S_11833673', 'S_11833686',
    'S_11833689', 'S_11833694', 'S_11833702', 'S_11833709', 'S_11833713', 'S_11833723', 'S_11833726', 'S_11833732', 'S_11833736', 'S_11833746', 'S_11833750', 'S_11833754',
    'S_11833775', 'S_11833790', 'S_11833800', 'S_11833830', 'S_11833848', 'S_11833861', 'S_11833866', 'S_11833914', 'S_11833935', 'S_11833939', 'S_11833944', 'S_11833963',
    'S_11834035', 'S_11834052', 'S_11834058', 'S_11834067', 'S_11834068', 'S_11834088', 'S_11840175', 'S_11841378', 'S_11841473', 'S_11841594', 'S_11841596', 'S_11842909',
    'S_11842955', 'S_11843288', 'S_11845027', 'S_11845056', 'S_11845479', 'S_11845483', 'S_11845538', 'S_11845736', 'S_11846075', 'S_11846319', 'S_11846325', 'S_11846751',
    'S_11846975', 'S_11848177', 'S_11849023', 'S_11849821', 'S_11850030', 'S_11850978', 'S_11851325', 'S_11853647', 'S_11854164', 'S_11857246', 'S_11858002', 'S_11858166',
    'S_11858948', 'S_11861075', 'S_11861650', 'S_11861667', 'S_11863639', 'S_11863641', 'S_11863647', 'S_11870767', 'S_11871096', 'S_11871185', 'S_11871263', 'S_11879458',
    'S_11882082', 'S_11883135', 'S_11885038', 'S_11887602', 'S_11888708', 'S_11888761', 'S_11894505', 'S_11896442', 'S_11897132', 'S_11897533', 'S_11898954', 'S_11902330',
    'S_11903702', 'S_11903887', 'S_11904505', 'S_11906389', 'S_11914026', 'S_11914380', 'S_11914736', 'S_11915124', 'S_11917376', 'S_11917577', 'S_11917595', 'S_11917783',
    'S_11917848', 'S_11917874', 'S_11917942', 'S_11918304', 'S_11918620', 'S_11919327', 'S_11920593', 'S_11922958', 'S_11922986', 'S_11923783', 'S_11924718', 'S_11924870',
    'S_11924931', 'S_11924977', 'S_11925056', 'S_11925687', 'S_11925809', 'S_11927673', 'S_11927721', 'S_11928177', 'S_11930933', 'S_11931904', 'S_11933630', 'S_11934368',
    'S_11934593', 'S_11937967', 'S_11938646', 'S_11942215', 'S_11943794', 'S_12000348', 'S_12000429', 'S_12009126', 'S_12012025', 'S_12031544', 'S_12036278', 'S_12048424',
    'S_12071294', 'S_12083656', 'S_12083871', 'S_12083927', 'S_12084428', 'S_12085373', 'S_12085584', 'S_12085862', 'S_12092851', 'S_12110976', 'S_12127137', 'S_12127227',
    'S_12128912', 'S_12147004', 'S_12148648', 'S_12157119', 'S_12157161', 'S_12157296', 'S_12157304', 'S_12157481', 'S_12157529', 'S_12157582', 'S_12157662', 'S_12157742',
    'S_12157914', 'S_12159852', 'S_12159942', 'S_12159945', 'S_12160171', 'S_12161105', 'S_12161452', 'S_12161468', 'S_12177924', 'S_12195399', 'S_12204049', 'S_12208687',
    'S_12209701', 'S_12214210', 'S_12214384', 'S_12216039', 'S_12220469', 'S_12220697', 'S_12220756', 'S_12223297', 'S_12226425', 'S_12228571', 'S_12232812', 'S_12236644',
    'S_12236737', 'S_12236818', 'S_12236831', 'S_12236840', 'S_12236852', 'S_12236875', 'S_12236953', 'S_12239247', 'S_12261671', 'S_12288967', 'S_12324807', 'S_12326623',
    'S_12338301', 'S_12338304', 'S_12342602', 'S_12345428', 'S_12346012', 'S_12346151', 'S_12349091', 'S_12365881', 'S_12365909', 'S_12365929', 'S_12365964', 'S_12366316',
    'S_12367709', 'S_12368850', 'S_12369709', 'S_12409361', 'S_12415938', 'S_12451289', 'S_12451314', 'S_12451355', 'S_12451407', 'S_12451702', 'S_12452337', 'S_12462818',
    'S_12466613', 'S_12466668', 'S_12466703', 'S_12466711', 'S_12466776', 'S_12466900', 'S_12466933', 'S_12467250', 'S_12468209', 'S_12468534', 'S_12468689', 'S_12468893',
    'S_12485092', 'S_12493449', 'S_12511199', 'S_12511296', 'S_12511329', 'S_12511349', 'S_12544307', 'S_12556280', 'S_12568939', 'S_12599849', 'S_12600032', 'S_12600154',
    'S_12600277', 'S_12601199', 'S_12601430', 'S_12601464', 'S_12602145', 'S_12602146', 'S_12602302', 'S_12602573', 'S_12602754', 'S_12602806', 'S_12605130', 'S_12605920',
    'S_12607324', 'S_12613334', 'S_12614508', 'S_12614928', 'S_12615687', 'S_12616645', 'S_12616648', 'S_12616649', 'S_12616662', 'S_12616860', 'S_12617103', 'S_12617158',
    'S_12617187', 'S_12617250', 'S_12617265', 'Y_000013', 'Y_000026', 'Y_000032', 'Y_000071', 'Y_000072', 'Y_000079', 'Y_000111', 'Y_000131', 'Y_000155',
    'Y_000202', 'Y_000211', 'Y_000223', 'Y_000260', 'Y_000273', 'Y_000281', 'Y_000297', 'Y_000308', 'Y_000309', 'Y_000314', 'Y_000440', 'Y_000456',
    'Y_000460', 'Y_000473', 'Y_000475', 'Y_000481', 'Y_000499', 'Y_000500', 'Y_000546', 'Y_000587', 'Y_000589', 'Y_000595', 'Y_000603', 'Y_000606',
    'Y_000613', 'Y_000614', 'Y_000616', 'Y_000630', 'Y_000662', 'Y_000665', 'Y_000668', 'Y_000671', 'Y_000683', 'Y_000694', 'Y_000695', 'Y_000696',
    'Y_000698', 'Y_000703', 'Y_000705', 'Y_000707', 'Y_000717', 'Y_000730', 'Y_000731', 'Y_000736', 'Y_000737', 'Y_000739', 'Y_000743', 'Y_000747',
    'Y_000750', 'Y_000758', 'Y_000761', 'Y_000762', 'Y_000765', 'Y_000777', 'Y_000785', 'Y_000797', 'Y_000798', 'Y_000806', 'Y_000825', 'Y_000828',
    'Y_000844', 'Y_000858', 'Y_000872', 'Y_000874', 'Y_000882', 'Y_000892', 'Y_000920', 'Y_000990', 'Y_000991', 'Y_000992', 'Y_001013', 'Y_001022',
    'Y_001037', 'Y_001134', 'Y_001147', 'Y_001148', 'Y_001166', 'Y_001167', 'Y_001168', 'Y_001169', 'Y_001173', 'Y_001176', 'Y_001181', 'Y_001240',
    'Y_001244', 'Y_001291', 'Y_001325', 'Y_001326', 'Y_001443', 'Y_001560', 'Y_001564', 'Y_001570', 'Y_001595', 'Y_001660', 'Y_001672', 'Y_001778',
    'Y_001788', 'Y_001804', 'Y_001854', 'Y_001867', 'Y_001888', 'Y_001917', 'Y_001918', 'Y_001939', 'Y_001944', 'Y_001970', 'Y_002026', 'Y_002029',
    'Y_002031', 'Y_002032', 'Y_002048', 'Y_002051', 'Y_002069', 'Y_002071', 'Y_002099', 'Y_002106', 'Y_002107', 'Y_002108', 'Y_002130', 'Y_002134',
    'Y_002136', 'Y_002147', 'Y_002159', 'Y_002174', 'Y_002182', 'Y_002193', 'Y_002196', 'Y_002207', 'Y_002212', 'Y_002214', 'Y_002250', 'Y_002278',
    'Y_002299', 'Y_002336', 'Y_002337', 'Y_002376', 'Y_002387', 'Y_002403', 'Y_002410', 'Y_002431', 'Y_002440', 'Y_002458', 'Y_002461', 'Y_002500',
    'Y_002507', 'Y_002508', 'Y_002517', 'Y_002548', 'Y_002559', 'Y_002575', 'Y_002581', 'Y_002585', 'Y_002683', 'Y_002879', 'Y_002976', 'Y_003061',
    'Y_004807', 'Y_004841', 'Y_004843', 'Y_005898', 'Y_006290', 'Y_008232', 'Y_008513', 'Y_008537', 'Y_008646', 'Y_008863', 'Y_009115', 'Y_009317',
    'Y_010037', 'Y_010053', 'Y_010407', 'Y_010651', 'Y_010700', 'Y_010822', 'Y_011423', 'Y_011428', 'Y_011449', 'Y_011502', 'Y_011508', 'Y_011550',
    'Y_011563', 'Y_011593', 'Y_011594', 'Y_011654', 'Y_011724', 'Y_011789', 'Y_011799', 'Y_011859',
)


def is_smoke() -> bool:
    return os.environ.get("SMOKE", "0").strip() in ("1", "true", "True", "yes")


def find_data_root() -> Path:
    """Locate DsPCBSD+ Data_YOLO directory containing flat images/{train,val} and labels/train."""
    env_p = os.environ.get("PCB_DATA_ROOT")
    cands: List[Path] = []
    if env_p:
        cands.append(Path(env_p))
    for base in [Path.cwd(), Path(__file__).resolve().parent]:
        for anc in [base] + list(base.parents)[:6]:
            cands.append(anc / "Dataset" / "DsPCBSD+" / "Data_YOLO")
            cands.append(anc / "Data_YOLO")
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        # Prefer Data_YOLO and non-classified paths over class-subfoldered datasets
        found_parents = [p.parent for p in sorted(kaggle_in.glob("**/images"))]
        found_parents.sort(key=lambda p: (
            "classified" in str(p).lower(),
            p.name != "Data_YOLO",
            str(p),
        ))
        cands.extend(found_parents)
    for c in cands:
        img_tr = c / "images" / "train"
        img_val = c / "images" / "val"
        lbl_tr = c / "labels" / "train"
        if img_tr.is_dir() and img_val.is_dir() and lbl_tr.is_dir():
            has_flat_imgs = any(img_tr.glob("*.jpg")) or any(img_tr.glob("*.png")) or any(img_tr.glob("*.jpeg"))
            if has_flat_imgs:
                return c.resolve()
    raise FileNotFoundError(
        "DsPCBSD+ Data_YOLO root with flat images/{train,val} not found. "
        "Set PCB_DATA_ROOT or attach Kaggle dataset 'enisteper1/dataset-of-pcb-surface-defects-dspcbsd'."
    )


def find_input_artifact(filename: str, extra_roots: Sequence[Path] = ()) -> Path:
    """Locate an artifact across /kaggle/input/**, extra_roots, or local 04_Results."""
    search_roots: List[Path] = list(extra_roots)
    for p in (Path("/kaggle/input"), Path("/kaggle/working/outputs"), Path("04_Results"), Path("../04_Results"), Path("../../04_Results")):
        if p.exists():
            search_roots.append(p)
    cands = [filename]
    if filename.endswith(".json.gz"):
        cands.append(filename[:-3])  # Kaggle Datasets auto-decompress .gz uploads to .json
    for cand in cands:
        for r in search_roots:
            matches = sorted(r.glob(f"**/{cand}"))
            if matches:
                return matches[0].resolve()
    raise FileNotFoundError(f"Required input artifact '{filename}' not found under {search_roots}.")


def _index_images(folder: Path) -> Dict[str, Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    out: Dict[str, Path] = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            out[p.stem] = p.resolve()
    return out


def get_splits(data_root: Optional[Path] = None, smoke_n: Optional[int] = None) -> Dict[str, List[Path]]:
    """Return disjoint train_7000, ival_1208, and test_2051 image path lists."""
    root = find_data_root() if data_root is None else Path(data_root)
    tr_map = _index_images(root / "images" / "train")
    te_map = _index_images(root / "images" / "val")

    ival_set = set(IVAL_STEMS)
    assert len(IVAL_STEMS) == 1208 and len(ival_set) == 1208, f"Expected 1208 unique IVAL stems, got {len(ival_set)}"
    missing = ival_set - set(tr_map.keys())
    assert not missing, f"{len(missing)} IVAL stems missing from {root / 'images' / 'train'}"

    train_7000 = [tr_map[s] for s in sorted(tr_map.keys()) if s not in ival_set]
    ival_1208 = [tr_map[s] for s in sorted(ival_set)]
    test_2051 = [te_map[s] for s in sorted(te_map.keys())]

    assert len(train_7000) == 7000, f"Expected 7000 train images, got {len(train_7000)}"
    assert len(ival_1208) == 1208, f"Expected 1208 ival images, got {len(ival_1208)}"
    assert len(test_2051) == 2051, f"Expected 2051 test images, got {len(test_2051)}"
    assert not (set(p.stem for p in train_7000) & set(p.stem for p in ival_1208))

    if smoke_n is None and is_smoke():
        smoke_n = int(os.environ.get("SMOKE_N", "32"))
    if smoke_n is not None and smoke_n > 0:
        return {
            "train": train_7000[:smoke_n],
            "ival": ival_1208[:max(8, smoke_n // 2)],
            "test": test_2051[:max(8, smoke_n // 2)],
        }
    return {"train": train_7000, "ival": ival_1208, "test": test_2051}


def write_split_yaml(
    out_dir: Path,
    data_root: Optional[Path] = None,
    sr_root: Optional[Path] = None,
    smoke_n: Optional[int] = None,
) -> Path:
    """Write train.txt, ival.txt, test.txt and Ultralytics data.yaml under out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_root = Path(sr_root).resolve() if sr_root is not None else (find_data_root() if data_root is None else Path(data_root).resolve())
    splits = get_splits(target_root, smoke_n=smoke_n)

    for k, paths in splits.items():
        (out_dir / f"{k}.txt").write_text("\n".join(p.as_posix() for p in paths) + "\n", encoding="utf-8")

    yaml_path = out_dir / "data.yaml"
    names_block = "\n".join(f"  {i}: {CLASS_NAMES[i]}" for i in range(9))
    yaml_path.write_text(
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: {(out_dir / 'train.txt').resolve().as_posix()}\n"
        f"val: {(out_dir / 'ival.txt').resolve().as_posix()}\n"
        f"test: {(out_dir / 'test.txt').resolve().as_posix()}\n"
        f"nc: 9\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    return yaml_path


def label_path_for_image(img_path: Path) -> Path:
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img_path.parent.parent / "labels" / img_path.parent.name / f"{img_path.stem}.txt"


def read_gt(split_paths: Sequence[Path]) -> Dict[str, Tuple[int, int, np.ndarray]]:
    """Return {stem: (W, H, array[[cls, x1, y1, x2, y2] normalized])}."""
    gt: Dict[str, Tuple[int, int, np.ndarray]] = {}
    for img_p in split_paths:
        im = cv2.imread(str(img_p))
        if im is None:
            raise FileNotFoundError(f"Could not read image {img_p}")
        h, w = im.shape[:2]
        lbl_p = label_path_for_image(img_p)
        rows = []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                ps = line.strip().split()
                if len(ps) >= 5:
                    c = int(ps[0])
                    xc, yc, bw, bh = map(float, ps[1:5])
                    x1 = max(0.0, min(1.0, xc - bw / 2.0))
                    y1 = max(0.0, min(1.0, yc - bh / 2.0))
                    x2 = max(0.0, min(1.0, xc + bw / 2.0))
                    y2 = max(0.0, min(1.0, yc + bh / 2.0))
                    if x2 > x1 and y2 > y1:
                        rows.append([c, x1, y1, x2, y2])
        arr = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 5), dtype=np.float64)
        gt[img_p.stem] = (w, h, arr)
    return gt


def predict_split(
    model: Any,
    paths: Sequence[Path],
    imgsz: int = 640,
    conf: float = 0.001,
    max_det: int = 300,
    device: Any = 0,
    preprocess: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    half: bool = False,
) -> Dict[str, np.ndarray]:
    """Run Ultralytics model over paths and return {stem: [N,6] (x1,y1,x2,y2 norm, score, cls)}."""
    out: Dict[str, np.ndarray] = {}
    for p in paths:
        src: Any = str(p)
        if preprocess is not None:
            im = cv2.imread(str(p))
            src = preprocess(im)
        r = model.predict(
            source=src, imgsz=imgsz, conf=conf, iou=0.7, max_det=max_det,
            device=device, half=half, verbose=False,
        )[0]
        b = r.boxes
        if b is None or len(b) == 0:
            out[p.stem] = np.zeros((0, 6), dtype=np.float64)
        else:
            xyxyn = b.xyxyn.cpu().numpy().clip(0.0, 1.0)
            sc = b.conf.cpu().numpy().reshape(-1, 1)
            cl = b.cls.cpu().numpy().reshape(-1, 1)
            out[p.stem] = np.hstack([xyxyn, sc, cl]).astype(np.float64)
    return out


def save_preds(preds: Dict[str, np.ndarray], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serial = {k: np.round(v, 6).tolist() for k, v in preds.items()}
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(serial, f)
    return path


def load_preds(path: Path) -> Dict[str, np.ndarray]:
    path = Path(path)
    is_gz = path.read_bytes()[:2] == b"\x1f\x8b"
    opener = gzip.open if is_gz else open
    with opener(path, "rt", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, np.ndarray] = {}
    for k, v in raw.items():
        arr = np.asarray(v, dtype=np.float64)
        out[k] = arr.reshape(-1, 6) if len(arr) else np.zeros((0, 6), dtype=np.float64)
    return out


def _box_iou_mat(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float64)
    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    a2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union = a1[:, None] + a2[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def coco_eval(gt: Dict[str, Tuple[int, int, np.ndarray]], preds: Dict[str, np.ndarray], max_det: int = 300) -> Dict[str, Any]:
    """Evaluate COCO AP@50, AP@50-95, per-class AP, and scale-wise (micro/meso/macro) AP/AR.

    Uses normalized 1000x1000 space per image so IoU is scale-invariant and area = rho * 1e6.
    """
    stems = sorted(gt.keys())
    images = [{"id": i + 1, "file_name": s, "width": 1000, "height": 1000} for i, s in enumerate(stems)]
    categories = [{"id": c, "name": CLASS_NAMES[c]} for c in range(9)]
    annotations = []
    dets = []
    ann_id = 1
    for idx, s in enumerate(stems):
        img_id = idx + 1
        _, _, garr = gt[s]
        for row in garr:
            c = int(row[0])
            x1, y1, x2, y2 = row[1:5] * 1000.0
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            area = bw * bh
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": c,
                "bbox": [float(x1), float(y1), float(bw), float(bh)],
                "area": float(area), "iscrowd": 0,
            })
            ann_id += 1
        parr = preds.get(s, np.zeros((0, 6)))
        if len(parr):
            order = np.argsort(-parr[:, 4])[:max_det]
            for row in parr[order]:
                x1, y1, x2, y2 = row[:4] * 1000.0
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if bw <= 0.0 or bh <= 0.0:
                    continue
                dets.append({
                    "image_id": img_id, "category_id": int(row[5]),
                    "bbox": [float(x1), float(y1), float(bw), float(bh)],
                    "score": float(row[4]),
                })

    COCO, COCOeval, coco_backend = _get_coco()
    coco_gt = COCO()
    coco_gt.dataset = {"images": images, "annotations": annotations, "categories": categories}
    coco_gt.createIndex()
    if len(dets) == 0:
        per_class = {CLASS_NAMES[c]: {"ap50": 0.0, "ap50_95": 0.0} for c in range(9)}
        per_scale = {k: {"ap50": 0.0, "ap50_95": 0.0, "ar": 0.0} for k in ("all", "micro", "meso", "macro")}
        return {"mAP50": 0.0, "mAP50_95": 0.0, "per_class": per_class, "per_scale": per_scale, "backend": coco_backend}

    coco_dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.areaRng = [[0.0, 1e12], [0.0, 5000.0], [5000.0, 30000.0], [30000.0, 1e12]]
    ev.params.areaRngLbl = ["all", "micro", "meso", "macro"]
    ev.params.maxDets = [1, 10, max_det]
    ev.evaluate()
    ev.accumulate()

    prec = ev.eval["precision"]  # [T, R, K, A, M]
    rec = ev.eval["recall"]      # [T, K, A, M]
    m_idx = len(ev.params.maxDets) - 1

    def _mean_valid(arr: np.ndarray) -> float:
        v = arr[arr > -1]
        return float(np.mean(v)) if v.size else 0.0

    per_scale: Dict[str, Dict[str, float]] = {}
    for a_idx, lbl in enumerate(ev.params.areaRngLbl):
        per_scale[lbl] = {
            "ap50": _mean_valid(prec[0, :, :, a_idx, m_idx]),
            "ap50_95": _mean_valid(prec[:, :, :, a_idx, m_idx]),
            "ar": _mean_valid(rec[:, :, a_idx, m_idx]),
        }

    per_class: Dict[str, Dict[str, float]] = {}
    for c in range(9):
        per_class[CLASS_NAMES[c]] = {
            "ap50": _mean_valid(prec[0, :, c, 0, m_idx]),
            "ap50_95": _mean_valid(prec[:, :, c, 0, m_idx]),
        }

    return {
        "mAP50": per_scale["all"]["ap50"],
        "mAP50_95": per_scale["all"]["ap50_95"],
        "per_class": per_class,
        "per_scale": per_scale,
        "backend": coco_backend,
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def prf_at_conf(
    gt: Dict[str, Tuple[int, int, np.ndarray]],
    preds: Dict[str, np.ndarray],
    conf: float = 0.25,
    iou_thr: float = 0.50,
) -> Dict[str, Any]:
    """Class-wise greedy matching at operating conf. Returns instance counts, Wilson CIs, per-image counts, GT hit vector."""
    stems = sorted(gt.keys())
    tp_tot = fp_tot = fn_tot = gt_tot = 0
    per_img_counts = np.zeros((len(stems), 3), dtype=np.int64)
    gt_hits: List[int] = []
    per_class_counts = {c: [0, 0, 0, 0] for c in range(9)}  # tp, fp, fn, gt

    for i, s in enumerate(stems):
        _, _, garr = gt[s]
        parr = preds.get(s, np.zeros((0, 6)))
        parr = parr[parr[:, 4] >= conf] if len(parr) else parr
        itp = ifp = ifn = 0
        img_hits = np.zeros(len(garr), dtype=np.int64)

        for c in range(9):
            g_idx = np.where(garr[:, 0].astype(int) == c)[0] if len(garr) else np.zeros(0, dtype=int)
            cg = garr[g_idx, 1:5] if len(g_idx) else np.zeros((0, 4))
            cp = parr[parr[:, 5].astype(int) == c] if len(parr) else np.zeros((0, 6))
            per_class_counts[c][3] += len(cg)

            if len(cp) == 0:
                ifn += len(cg)
                per_class_counts[c][2] += len(cg)
                continue
            cp = cp[np.argsort(-cp[:, 4])]
            if len(cg) == 0:
                ifp += len(cp)
                per_class_counts[c][1] += len(cp)
                continue

            ious = _box_iou_mat(cp[:, :4], cg)
            used = np.zeros(len(cg), dtype=bool)
            for pi in range(len(cp)):
                avail = np.where(~used)[0]
                if len(avail):
                    k = avail[int(np.argmax(ious[pi, avail]))]
                    if ious[pi, k] >= iou_thr:
                        used[k] = True
                        img_hits[g_idx[k]] = 1
                        itp += 1
                        per_class_counts[c][0] += 1
                    else:
                        ifp += 1
                        per_class_counts[c][1] += 1
                else:
                    ifp += 1
                    per_class_counts[c][1] += 1
            miss = int((~used).sum())
            ifn += miss
            per_class_counts[c][2] += miss

        tp_tot += itp
        fp_tot += ifp
        fn_tot += ifn
        gt_tot += len(garr)
        per_img_counts[i] = [itp, ifp, ifn]
        gt_hits.extend(img_hits.tolist())

    prec = tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) else 0.0
    rec = tp_tot / (tp_tot + fn_tot) if (tp_tot + fn_tot) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    f1_ci = wilson_ci(2 * tp_tot, 2 * tp_tot + fp_tot + fn_tot)
    return {
        "tp": tp_tot, "fp": fp_tot, "fn": fn_tot, "gt": gt_tot,
        "precision": prec, "recall": rec, "f1": f1,
        "p_ci95": wilson_ci(tp_tot, tp_tot + fp_tot),
        "r_ci95": wilson_ci(tp_tot, gt_tot),
        "f1_ci95": f1_ci,
        "per_img_counts": per_img_counts,
        "gt_hits": np.asarray(gt_hits, dtype=np.int64),
        "per_class_counts": per_class_counts,
    }


def _to_eb_inputs(preds_list: Sequence[np.ndarray], skip_thr: float) -> Tuple[List[list], List[list], List[list]]:
    b_l, s_l, c_l = [], [], []
    for arr in preds_list:
        if len(arr):
            sub = arr[arr[:, 4] >= skip_thr]
        else:
            sub = np.zeros((0, 6))
        if len(sub):
            b_l.append(np.clip(sub[:, :4], 0.0, 1.0).tolist())
            s_l.append(sub[:, 4].tolist())
            c_l.append(sub[:, 5].astype(int).tolist())
        else:
            b_l.append([])
            s_l.append([])
            c_l.append([])
    return b_l, s_l, c_l


def _from_eb_outputs(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 6), dtype=np.float64)
    return np.column_stack([np.clip(boxes, 0.0, 1.0), scores, labels]).astype(np.float64)


def fuse_nms(preds_list: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None, iou_thr: float = 0.5, skip_thr: float = 0.001) -> np.ndarray:
    eb_nms, _, _ = _get_eb()
    b_l, s_l, c_l = _to_eb_inputs(preds_list, skip_thr)
    if not any(b_l):
        return np.zeros((0, 6), dtype=np.float64)
    b, s, c = eb_nms(b_l, s_l, c_l, weights=list(weights) if weights is not None else None, iou_thr=iou_thr)
    return _from_eb_outputs(b, s, c)


def fuse_soft_nms(preds_list: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None, iou_thr: float = 0.5, sigma: float = 0.5, skip_thr: float = 0.001) -> np.ndarray:
    _, eb_soft_nms, _ = _get_eb()
    b_l, s_l, c_l = _to_eb_inputs(preds_list, skip_thr)
    if not any(b_l):
        return np.zeros((0, 6), dtype=np.float64)
    b, s, c = eb_soft_nms(
        b_l, s_l, c_l, weights=list(weights) if weights is not None else None,
        iou_thr=iou_thr, sigma=sigma, thresh=skip_thr, method=2,
    )
    return _from_eb_outputs(b, s, c)


def fuse_wbf_stock(preds_list: Sequence[np.ndarray], weights: Sequence[float] = (1.0, 1.5), iou_thr: float = 0.5, skip_thr: float = 0.001) -> np.ndarray:
    _, _, eb_wbf = _get_eb()
    b_l, s_l, c_l = _to_eb_inputs(preds_list, skip_thr)
    if not any(b_l):
        return np.zeros((0, 6), dtype=np.float64)
    b, s, c = eb_wbf(b_l, s_l, c_l, weights=list(weights), iou_thr=iou_thr, skip_box_thr=skip_thr, conf_type="avg")
    return _from_eb_outputs(b, s, c)


def fuse_v2_deployed(
    yolo_arr: np.ndarray,
    detr_arr: np.ndarray,
    weights: Tuple[float, float] = (1.0, 1.5),
    iou_thr: float = 0.50,
    skip_thr: float = 0.01,
    conf_thr: float = 0.0,
) -> np.ndarray:
    """Exact port of backend/app/pipeline.py::fuse_predictions_wbf (v2 code path)."""
    _, _, eb_wbf = _get_eb()
    w_y, w_d = float(weights[0]), float(weights[1])
    ya = yolo_arr[yolo_arr[:, 4] >= skip_thr] if len(yolo_arr) else np.zeros((0, 6))
    da = detr_arr[detr_arr[:, 4] >= skip_thr] if len(detr_arr) else np.zeros((0, 6))
    if len(ya) == 0 and len(da) == 0:
        return np.zeros((0, 6), dtype=np.float64)
    if len(ya) == 0:
        keep = da[:, 4] * (w_d / (w_y + w_d)) >= conf_thr
        out = da[keep].copy()
        out[:, 4] = out[:, 4] * 0.5
        return out
    if len(da) == 0:
        keep = ya[:, 4] * (w_y / (w_y + w_d)) >= conf_thr
        out = ya[keep].copy()
        out[:, 4] = out[:, 4] * 0.5
        return out

    b, s, c = eb_wbf(
        [np.clip(ya[:, :4], 0.0, 1.0).tolist(), np.clip(da[:, :4], 0.0, 1.0).tolist()],
        [ya[:, 4].tolist(), da[:, 4].tolist()],
        [ya[:, 5].astype(int).tolist(), da[:, 5].astype(int).tolist()],
        weights=[w_y, w_d], iou_thr=iou_thr, skip_box_thr=skip_thr, conf_type="avg",
    )
    out = _from_eb_outputs(b, s, c)
    if conf_thr > 0.0 and len(out):
        out = out[out[:, 4] >= conf_thr]
    return out


def fuse_cdwbf(
    preds_list: Sequence[np.ndarray],
    weights: Sequence[float] = (1.0, 1.5),
    iou_thr: float = 0.50,
    skip_thr: float = 0.001,
) -> np.ndarray:
    """Confidence-Discounted Weighted Box Fusion (exact Eq. 8 / Eq. 9 / Proposition 3).

    Enforces |C| <= M distinct detectors per cluster and applies min(|C|, M) / M.
    """
    m_total = len(preds_list)
    assert len(weights) == m_total
    pts = []
    for mid, arr in enumerate(preds_list):
        if len(arr):
            mask = arr[:, 4] >= skip_thr
            if mask.any():
                sub = arr[mask]
                pts.append(np.column_stack([sub, np.full(len(sub), mid, dtype=np.float64)]))
    if not pts:
        return np.zeros((0, 6), dtype=np.float64)
    comb = np.vstack(pts)
    out = []
    for c in np.unique(comb[:, 5]):
        sub = comb[comb[:, 5] == c]
        sub = sub[np.argsort(-sub[:, 4])]
        clusters: List[Dict[str, Any]] = []
        for row in sub:
            b = np.clip(row[:4], 0.0, 1.0)
            s = float(row[4])
            mid = int(row[6])
            w = float(weights[mid])
            best_k = -1
            if clusters:
                cboxes = np.asarray([cl["box"] for cl in clusters])
                ious = _box_iou_mat(b[None, :], cboxes)[0]
                elig = [ci for ci, cl in enumerate(clusters) if mid not in cl["mods"] and ious[ci] >= iou_thr]
                if elig:
                    best_k = max(elig, key=lambda ci: float(ious[ci]))
            if best_k == -1:
                clusters.append({
                    "box": b.copy(),
                    "swc_b": b * (w * s),
                    "swc": w * s,
                    "sw": w,
                    "mods": {mid},
                })
            else:
                cl = clusters[best_k]
                cl["swc_b"] += b * (w * s)
                cl["swc"] += w * s
                cl["sw"] += w
                cl["mods"].add(mid)
                cl["box"] = cl["swc_b"] / max(cl["swc"], 1e-12)
        for cl in clusters:
            cf = (cl["swc"] / max(cl["sw"], 1e-12)) * (min(len(cl["mods"]), m_total) / float(m_total))
            out.append([cl["box"][0], cl["box"][1], cl["box"][2], cl["box"][3], min(1.0, cf), float(c)])
    return np.asarray(out, dtype=np.float64) if out else np.zeros((0, 6), dtype=np.float64)


def fuse_split(preds_dicts: Sequence[Dict[str, np.ndarray]], fn: Callable[..., np.ndarray], **kwargs: Any) -> Dict[str, np.ndarray]:
    stems = sorted(preds_dicts[0].keys())
    return {s: fn([d.get(s, np.zeros((0, 6))) for d in preds_dicts], **kwargs) for s in stems}


def tune_conf_on_ival(gt_ival: Dict[str, Tuple[int, int, np.ndarray]], preds_ival: Dict[str, np.ndarray]) -> Tuple[float, pd.DataFrame]:
    """Select operating confidence threshold maximizing F1 strictly on internal_val_1208."""
    rows = []
    for c in np.round(np.arange(0.10, 0.76, 0.05), 2):
        res = prf_at_conf(gt_ival, preds_ival, conf=float(c))
        rows.append({"conf": float(c), "precision": res["precision"], "recall": res["recall"], "f1": res["f1"]})
    df = pd.DataFrame(rows)
    best_conf = float(df.loc[df["f1"].idxmax(), "conf"])
    return best_conf, df


def tune_fusion_on_ival(
    gt_ival: Dict[str, Tuple[int, int, np.ndarray]],
    y_ival: Dict[str, np.ndarray],
    d_ival: Dict[str, np.ndarray],
    iou_grid: Sequence[float] = (0.4, 0.5, 0.55, 0.6, 0.7),
    w_detr_grid: Sequence[float] = (0.5, 0.67, 1.0, 1.5, 2.0),
    skip_grid: Sequence[float] = (0.001, 0.01, 0.05),
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    """Tune fusion hyperparameters strictly on internal_val_1208. Returns best config per method + full sensitivity grid."""
    grid_rows = []
    stems = sorted(gt_ival.keys())

    # 1. NMS & Soft-NMS (tune iou_thr + skip_thr; weights fixed equal)
    for mname, fn in (("NMS", fuse_nms), ("Soft-NMS", fuse_soft_nms)):
        for iou in iou_grid:
            for sk in skip_grid:
                fp = {s: fn([y_ival[s], d_ival[s]], iou_thr=iou, skip_thr=sk) for s in stems}
                ev = coco_eval(gt_ival, fp)
                bconf, _ = tune_conf_on_ival(gt_ival, fp)
                f1_best = prf_at_conf(gt_ival, fp, conf=bconf)["f1"]
                grid_rows.append({
                    "method": mname, "iou_thr": iou, "w_yolo": 1.0, "w_detr": 1.0,
                    "skip_thr": sk, "mAP50": ev["mAP50"], "mAP50_95": ev["mAP50_95"],
                    "best_conf": bconf, "ival_best_f1": f1_best,
                })

    # 2. Stock WBF, v2 Deployed, CD-WBF
    for mname, fn in (("Stock-WBF", fuse_wbf_stock), ("CD-WBF", fuse_cdwbf)):
        for iou in iou_grid:
            for wd in w_detr_grid:
                for sk in skip_grid:
                    fp = {s: fn([y_ival[s], d_ival[s]], weights=(1.0, wd), iou_thr=iou, skip_thr=sk) for s in stems}
                    ev = coco_eval(gt_ival, fp)
                    bconf, _ = tune_conf_on_ival(gt_ival, fp)
                    f1_best = prf_at_conf(gt_ival, fp, conf=bconf)["f1"]
                    grid_rows.append({
                        "method": mname, "iou_thr": iou, "w_yolo": 1.0, "w_detr": wd,
                        "skip_thr": sk, "mAP50": ev["mAP50"], "mAP50_95": ev["mAP50_95"],
                        "best_conf": bconf, "ival_best_f1": f1_best,
                    })

    # 3. v2-Deployed code path (fixed skip=0.01 at default or tuned iou/weights)
    for iou in (0.4, 0.5, 0.6):
        for wd in (1.0, 1.5):
            fp = {s: fuse_v2_deployed(y_ival[s], d_ival[s], weights=(1.0, wd), iou_thr=iou, skip_thr=0.01) for s in stems}
            ev = coco_eval(gt_ival, fp)
            bconf, _ = tune_conf_on_ival(gt_ival, fp)
            f1_best = prf_at_conf(gt_ival, fp, conf=bconf)["f1"]
            grid_rows.append({
                "method": "v2-Deployed", "iou_thr": iou, "w_yolo": 1.0, "w_detr": wd,
                "skip_thr": 0.01, "mAP50": ev["mAP50"], "mAP50_95": ev["mAP50_95"],
                "best_conf": bconf, "ival_best_f1": f1_best,
            })

    df = pd.DataFrame(grid_rows)
    best: Dict[str, Dict[str, Any]] = {}
    for mname in ("NMS", "Soft-NMS", "Stock-WBF", "CD-WBF", "v2-Deployed"):
        sub = df[df["method"] == mname]
        row = sub.loc[sub["mAP50_95"].idxmax()].to_dict()
        best[mname] = row

    # Equal-weight CD-WBF (1:1) tuned over iou & skip
    sub_eq = df[(df["method"] == "CD-WBF") & (df["w_detr"] == 1.0)]
    best["CD-WBF-Equal"] = sub_eq.loc[sub_eq["mAP50_95"].idxmax()].to_dict()

    # Paper fixed CD-WBF (1:1.5, iou=0.5, skip=0.001)
    sub_fix = df[(df["method"] == "CD-WBF") & (df["w_detr"] == 1.5) & (df["iou_thr"] == 0.5) & (df["skip_thr"] == 0.001)]
    best["CD-WBF-Fixed15"] = sub_fix.iloc[0].to_dict()
    return best, df


def arr_features(img_bgr: np.ndarray) -> Dict[str, float]:
    """Compute ARR features on native image matching DefectScaleRouter.route_single inference branch."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150)
    d_edge = float(np.count_nonzero(edges) / (h * w))

    blurred = cv2.GaussianBlur(gray, (31, 31), 0)
    sigma_contrast = float(np.std(cv2.absdiff(gray, blurred)))

    fshift = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.abs(fshift) ** 2
    cy, cx = h // 2, w // 2
    radius = min(h, w) // 8
    y, x = np.ogrid[:h, :w]
    low = np.sum(mag[(x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2])
    tot = np.sum(mag)
    eta_hf = float((tot - low) / tot) if tot > 0 else 0.0

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "d_edge": d_edge,
        "sigma_contrast": sigma_contrast,
        "eta_hf": eta_hf,
        "lap_var": lap_var,
        "width": float(w),
        "height": float(h),
    }


def arr_route_v2(feat: Dict[str, float], te: float = 0.030, tc: float = 25.0, thf: float = 0.700) -> bool:
    return bool((feat["d_edge"] < te and feat["sigma_contrast"] < tc) or (feat["eta_hf"] < thf))


def oracle_route(gt_arr: np.ndarray, tau_area: float = 0.005) -> bool:
    if len(gt_arr) == 0:
        return False
    areas = (gt_arr[:, 3] - gt_arr[:, 1]) * (gt_arr[:, 4] - gt_arr[:, 2])
    return bool(float(np.min(areas)) < tau_area)


def bicubic_unsharp_x2(img_bgr: np.ndarray, scale: int = 2, alpha: float = 1.5, sigma: float = 3.0) -> np.ndarray:
    """Backend/notebook 2x bicubic + unsharp mask (no CLAHE), applied on native crop before letterbox."""
    h, w = img_bgr.shape[:2]
    up = cv2.resize(img_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(up, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(up, 1.0 + alpha, blurred, -alpha, 0)


def enhanced_bicubic_x2(img_bgr: np.ndarray, scale: int = 2) -> np.ndarray:
    """Exact port of ai_workplace/src/super_resolution.py::SuperResolver.enhanced_bicubic_upscale."""
    h, w = img_bgr.shape[:2]
    up = cv2.resize(img_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    gaussian = cv2.GaussianBlur(up, (0, 0), 3)
    sharpened = cv2.addWeighted(up, 1.5, gaussian, -0.5, 0)
    try:
        lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    except Exception:
        return sharpened


class SwinIRx2:
    """Pretrained DIV2K SwinIR-light x2 wrapper (002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth)."""

    WEIGHT_URL = "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"

    def __init__(self, work_dir: Path, device: str = "cuda"):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        swin_dir = self.work_dir / "SwinIR"
        if not swin_dir.exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/JingyunLiang/SwinIR.git", str(swin_dir)], check=True)
        wt_path = self.work_dir / "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
        if not wt_path.exists():
            urllib.request.urlretrieve(self.WEIGHT_URL, str(wt_path))

        if str(swin_dir) not in sys.path:
            sys.path.insert(0, str(swin_dir))
        from models.network_swinir import SwinIR

        self.model = SwinIR(
            upscale=2, in_chans=3, img_size=64, window_size=8, img_range=1.0,
            depths=[6, 6, 6, 6], embed_dim=60, num_heads=[6, 6, 6, 6],
            mlp_ratio=2, upsampler="pixelshuffledirect", resi_connection="1conv",
        ).to(self.device).eval()
        ckpt = torch.load(str(wt_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["params"] if "params" in ckpt else ckpt, strict=True)

    @torch.no_grad()
    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        """Apply 2x SwinIR-light on native crop; returns 2*H x 2*W BGR image (no 640 resize)."""
        h, w = img_bgr.shape[:2]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t = torch.nn.functional.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
        out = self.model(t)[..., : h * 2, : w * 2].clamp(0.0, 1.0)
        sr_rgb = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR)


def seed_summary(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0.0:
        se = std / math.sqrt(n)
        t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
        lo, hi = mean - t_crit * se, mean + t_crit * se
    else:
        lo = hi = mean
    return {"n": int(n), "mean": mean, "std": std, "ci95_lo": lo, "ci95_hi": hi}


def paired_t(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if len(a) < 2 or np.allclose(a - b, 0.0):
        return {"t_stat": 0.0, "p_value": 1.0, "mean_diff": float(np.mean(a - b))}
    t_stat, p_val = scipy_stats.ttest_rel(a, b)
    return {"t_stat": float(t_stat), "p_value": float(p_val), "mean_diff": float(np.mean(a - b))}


def paired_bootstrap_f1(
    counts_a: np.ndarray, counts_b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, float]:
    """Paired bootstrap over per-image (tp, fp, fn) counts for micro-averaged dataset F1 difference."""
    rng = np.random.default_rng(seed)
    n = len(counts_a)

    def _f1(c_sum: np.ndarray) -> np.ndarray:
        tp, fp, fn = c_sum[..., 0], c_sum[..., 1], c_sum[..., 2]
        den = 2.0 * tp + fp + fn
        return np.where(den > 0.0, (2.0 * tp) / np.maximum(den, 1e-12), 0.0)

    obs = float(_f1(counts_a.sum(axis=0)) - _f1(counts_b.sum(axis=0)))
    idx = rng.integers(0, n, size=(n_boot, n))
    sa = counts_a[idx].sum(axis=1)
    sb = counts_b[idx].sum(axis=1)
    diffs = _f1(sa) - _f1(sb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {"diff": obs, "ci95_lo": float(lo), "ci95_hi": float(hi), "p_value": min(1.0, p_two)}


def mcnemar_test(hits_a: np.ndarray, hits_b: np.ndarray) -> Dict[str, Any]:
    """McNemar test on paired binary GT-hit vectors (exact binomial if b+c < 25)."""
    a = np.asarray(hits_a, dtype=bool)
    b = np.asarray(hits_b, dtype=bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    tot = n10 + n01
    if tot == 0:
        return {"n10": 0, "n01": 0, "p_value": 1.0, "method": "exact"}
    if tot < 25:
        p = float(scipy_stats.binomtest(min(n10, n01), tot, 0.5, alternative="two-sided").pvalue)
        return {"n10": n10, "n01": n01, "p_value": p, "method": "exact_binom"}
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / float(tot)
    p = float(scipy_stats.chi2.sf(chi2, df=1))
    return {"n10": n10, "n01": n01, "chi2": float(chi2), "p_value": p, "method": "chi2_cc"}


def holm_correct(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def cohens_kappa(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n = len(yt)
    if n == 0:
        return 0.0
    po = float(np.mean(yt == yp))
    pe = float(np.mean(yt == 1) * np.mean(yp == 1) + np.mean(yt == 0) * np.mean(yp == 0))
    return (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 0.0


def roc_auc_safe(y_true: Sequence[bool], y_score: Sequence[float]) -> float:
    from sklearn.metrics import roc_auc_score
    yt = np.asarray(y_true, dtype=int)
    if len(np.unique(yt)) < 2:
        return 0.5
    return float(roc_auc_score(yt, np.asarray(y_score, dtype=np.float64)))


def class_confusion_iou50(
    gt: Dict[str, Tuple[int, int, np.ndarray]],
    preds: Dict[str, np.ndarray],
    conf: float = 0.25,
    iou_thr: float = 0.50,
) -> np.ndarray:
    """10x10 matrix: rows=true (0..8, 9=background FP), cols=pred (0..8, 9=missed FN)."""
    mat = np.zeros((10, 10), dtype=np.int64)
    for s, (_, _, garr) in gt.items():
        parr = preds.get(s, np.zeros((0, 6)))
        parr = parr[parr[:, 4] >= conf] if len(parr) else parr
        if len(parr) == 0:
            for g in garr:
                mat[int(g[0]), 9] += 1
            continue
        if len(garr) == 0:
            for p in parr:
                mat[9, int(p[5])] += 1
            continue
        parr = parr[np.argsort(-parr[:, 4])]
        ious = _box_iou_mat(parr[:, :4], garr[:, 1:5])
        used_g = np.zeros(len(garr), dtype=bool)
        for pi in range(len(parr)):
            avail = np.where(~used_g)[0]
            if len(avail):
                k = avail[int(np.argmax(ious[pi, avail]))]
                if ious[pi, k] >= iou_thr:
                    used_g[k] = True
                    mat[int(garr[k, 0]), int(parr[pi, 5])] += 1
                else:
                    mat[9, int(parr[pi, 5])] += 1
            else:
                mat[9, int(parr[pi, 5])] += 1
        for gi in np.where(~used_g)[0]:
            mat[int(garr[gi, 0]), 9] += 1
    return mat


def draw_failures(
    image_paths: Sequence[Path],
    gt: Dict[str, Tuple[int, int, np.ndarray]],
    preds: Dict[str, np.ndarray],
    out_path: Path,
    conf: float = 0.25,
    cols: int = 3,
    titles: Optional[Sequence[str]] = None,
) -> Path:
    """Render montage grid with GT in green and predictions in red."""
    import matplotlib.pyplot as plt
    n = len(image_paths)
    if n == 0:
        raise ValueError("No images passed to draw_failures")
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.2 * rows), dpi=300)
    axes_flat = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes_flat):
        if i >= n:
            ax.axis("off")
            continue
        p = image_paths[i]
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        for g in gt[p.stem][2]:
            x1, y1, x2, y2 = int(g[1] * w), int(g[2] * h), int(g[3] * w), int(g[4] * h)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 210, 0), 2)
            cv2.putText(im, f"GT:{CLASS_NAMES[int(g[0])]}", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 210, 0), 1)
        parr = preds.get(p.stem, np.zeros((0, 6)))
        for pr in parr[parr[:, 4] >= conf] if len(parr) else []:
            x1, y1, x2, y2 = int(pr[0] * w), int(pr[1] * h), int(pr[2] * w), int(pr[3] * h)
            cv2.rectangle(im, (x1, y1), (x2, y2), (235, 40, 40), 2)
            cv2.putText(im, f"{CLASS_NAMES[int(pr[5])]} {pr[4]:.2f}", (x1, min(h - 4, y2 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 40, 40), 1)
        ax.imshow(im)
        ax.set_title(titles[i] if titles else p.stem, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def log_env(out_path: Optional[Path] = None) -> Dict[str, Any]:
    try:
        import ultralytics
        ultra_ver = ultralytics.__version__
    except ImportError:
        ultra_ver = "not_installed"
    try:
        import onnxruntime as ort
        ort_ver = ort.__version__
    except ImportError:
        ort_ver = "not_installed"
    try:
        _, _, coco_backend = _get_coco()
    except ImportError:
        coco_backend = "not_installed"
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "ultralytics": ultra_ver,
        "onnxruntime": ort_ver,
        "coco_backend": coco_backend,
    }
    if torch.cuda.is_available():
        info["gpus"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3), 2),
            }
            for i in range(torch.cuda.device_count())
        ]
    try:
        lscpu = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5)
        if lscpu.returncode == 0:
            for line in lscpu.stdout.splitlines():
                if any(k in line for k in ("Model name", "Flags", "Thread(s)", "Core(s)")):
                    info.setdefault("lscpu", []).append(line.strip())
    except Exception:
        pass
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
