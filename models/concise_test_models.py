# models/concise_test_models.py

import torch
import torch.nn as nn
import torch.nn.functional as F


from models.test1_concise_model import T1_MODELS
from models.test2_concise_model import T2_MODELS
from models.test3_concise_model import T3_MODELS
from models.test4_concise_model import T4_MODELS
from models.test5_concise_model import T5_MODELS

ALL_FUSION_TEST_MODELS = T1_MODELS + T2_MODELS + T3_MODELS + T4_MODELS + T5_MODELS