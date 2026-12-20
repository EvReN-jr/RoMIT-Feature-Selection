"""Orijinal (makale sayılarını üreten) pipeline'ı import etmek için yardımcı."""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MAIN = os.path.join(ROOT, 'casper_t_pipeline', 'gamma_pfi_matchk_fix', 'main_study')
for p in (ROOT, MAIN):
    if p not in sys.path:
        sys.path.insert(0, p)
import importlib.util
_spec = importlib.util.spec_from_file_location('P_orig', os.path.join(MAIN, 'TDA_feature_selection_pipeline.py'))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
P.DATA_DIR = os.path.join(ROOT, 'data')
