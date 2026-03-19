cd ./retrieve
python tcm_emb.py #获取embedding
python build_triple_ids.py #获取子图
python tcm_train.py #训练三元组召回器
python tcm_inference.py #筛选三元组
