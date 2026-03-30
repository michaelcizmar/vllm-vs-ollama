# Use `--ipc=host` to make sure the shared memory is large enough.
docker run `
    --gpus all `
    -it `
    --rm `
    --ipc=host nvcr.io/nvidia/pytorch:23.10-py3