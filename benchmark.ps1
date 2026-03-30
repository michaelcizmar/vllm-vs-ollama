vllm bench serve `
  --backend openai-chat `
  --endpoint /v1/chat/completions `
  --model Qwen/Qwen3.5-397B-A17B `
  --dataset-name random `
  --random-input-len 2048 `
  --random-output-len 512 `
  --num-prompts 10 `
  --request-rate 20