FROM mcr.microsoft.com/azureml/curated/acpt-pytorch-2.2-cuda12.1@sha256:ef9a8d7173e304eacc1755f78614b23dfbc2c789fb487f6687173c59e6b807cb

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN /opt/conda/envs/ptca/bin/python -m venv /opt/mri-runtime
COPY bootstrap.lock.txt requirements.lock.txt /opt/mri-runtime/
RUN /opt/mri-runtime/bin/python -m pip install --no-cache-dir --require-hashes \
        -r /opt/mri-runtime/bootstrap.lock.txt \
    && /opt/mri-runtime/bin/python -m pip install --no-cache-dir --require-hashes \
        --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cu118 \
        -r /opt/mri-runtime/requirements.lock.txt \
    && /opt/mri-runtime/bin/python -m pip check \
    && /opt/mri-runtime/bin/python -c \
        "import torch, nnunetv2, nibabel, SimpleITK, mlflow, azureml.mlflow, jsonschema; assert torch.__version__ == '2.7.1+cu118'; assert torch.version.cuda == '11.8'; print('Pinned runtime imports passed; GPU execution not tested')" \
    && /opt/mri-runtime/bin/python -m pip freeze --all > /opt/mri-runtime/runtime-freeze.txt

ENV PATH="/opt/mri-runtime/bin:${PATH}" \
    VIRTUAL_ENV="/opt/mri-runtime" \
    PYTHONNOUSERSITE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

LABEL project="msd-brain-poc" \
      component="runtime" \
      source_curated_environment="acpt-pytorch-2.2-cuda12.1:38" \
      actual_runtime="Python 3.10; PyTorch 2.7.1; CUDA 11.8; nnU-Net 2.5.1"
