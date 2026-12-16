import numpy as np, torch
from unittest.mock import patch
from abus_classification.papers.zhou2021 import train as t

def test_completed_checkpoint(tmp_path,monkeypatch):
    monkeypatch.setattr(t,'DEVICE','cpu')
    model=t.MultiTaskVNet
    monkeypatch.setattr(t,'MultiTaskVNet',lambda scales:model(widths=(1,2,4,8),scales=scales))
    x=np.random.default_rng(0).random((4,16,16,16)).astype('f')
    args=(dict(vol=x,mask=x>.5),np.array([0,1,0,1]),np.array([0,1]),np.array([2,3]),1,0)
    first=t.train_eval(*args,ckpt_dir=tmp_path,name='fold1')
    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError):
        second=t.train_eval(*args,ckpt_dir=tmp_path,name='fold1')
    np.testing.assert_array_equal(first[0],second[0])
    assert first[1]==second[1]
