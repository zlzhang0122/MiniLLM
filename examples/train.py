import torch

from minillm import AutoModel, Trainer, LLM

torch.manual_seed(42)
torch.set_num_threads(1)
model = AutoModel.from_config("configs/model/mini.yaml")
trainer = Trainer(model)
trainer.pretrain("data/pretrain", epochs=50)
trainer.sft("data/sft", use_lora=True, epochs=150, lr=0.01)
trainer.save("outputs/my-model")

llm = LLM("outputs/my-model")
print(llm.generate("请解释 Flink Checkpoint 的工作原理"))
