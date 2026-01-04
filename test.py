from getitem import Data, Config
import numpy as np
import torch
import models_D2PRL_train as models
from torch.utils.data import DataLoader

train_path = "data"
input_size = 448
batchsize = 3
cfg = Config(
    train_path=train_path,
    mode="train",
    batch=batchsize,
    size=input_size,
)
data = Data(cfg, train_path=train_path)
train_data_loader = DataLoader(
    data, 
    batch_size=cfg.batch, 
    shuffle=True, 
    num_workers=8
)
device = torch.device("cuda:0")
np.random.seed(33)
torch.manual_seed(33)
torch.cuda.manual_seed_all(33)
model = models.DPM(input_size, batchsize, 32)
tmp_data = data.__getitem__(0)