import torch
from transformers import AutoModelForCausalLM

# Load the PyTorch model
model = AutoModelForCausalLM.from_pretrained("/Users/bharatbhushan/PycharmProjects/mobileLLM/onnx/pythonProject/src/resource/model/125M_layer_share")

# Dummy input for export
dummy_input = torch.randint(0, 1000, (1, 128))  # Adjust input shape as needed

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    "mobilellm_ls_125m.onnx",
    input_names=["input_ids"],
    output_names=["logits"],
    dynamic_axes={"input_ids": {0: "batch_size", 1: "seq_length"}},
)