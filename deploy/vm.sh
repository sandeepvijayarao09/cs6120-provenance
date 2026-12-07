#!/usr/bin/env bash
# One GCP VM serving the whole system: Ollama (the open LLM, on the GPU) and the app container, reached by IP on
# port 80. The course requires a model we serve, so nothing here calls an outside LLM API.
# Run from the repo root after `gcloud auth login` and `gcloud config set project <project>`.
#   ./deploy/vm.sh                 # g2-standard-8 with one L4 GPU, Gemma 4 12B (needs GPU quota >= 1)
#   SPOT=1 ./deploy/vm.sh          # spot VM: far cheaper, often in stock when on-demand isn't; Google may stop it
#   GPU=t4 ./deploy/vm.sh          # n1-standard-4 with one T4, when L4s are out of stock
#   GPU=0 ./deploy/vm.sh           # CPU only, no quota needed, slower answers
#   MODEL=gemma4:e2b ./deploy/vm.sh   # smaller model;  MODEL=qwen3:4b THINK=1 for a thinking model
# Stop it after the demo:  gcloud compute instances stop second-brain-gpu --zone us-east1-c
set -euo pipefail
ZONE=${ZONE:-us-central1-a}
NAME=${NAME:-second-brain}
MODEL=${MODEL:-gemma4:12b}
THINK=${THINK:-0}
GPU=${GPU:-1}

gcloud services enable compute.googleapis.com
if [ "$GPU" = t4 ]; then  # older, more often in stock; 16 GB is plenty for a 4B model
  ACCEL=(--machine-type n1-standard-4 --accelerator type=nvidia-tesla-t4,count=1)
else
  ACCEL=(--machine-type g2-standard-8 --accelerator type=nvidia-l4,count=1)
fi
if [ "$GPU" != 0 ]; then  # Deep Learning VM image: CUDA ready, the driver installs on first boot
  FAMILY=$(gcloud compute images list --project deeplearning-platform-release --no-standard-images \
           --filter "family~^common-cu.*ubuntu" --sort-by '~creationTimestamp' --limit 1 --format "value(family)")
  if [ "${SPOT:-0}" = 1 ]; then POLICY=(--provisioning-model SPOT --instance-termination-action STOP)
  else POLICY=(--maintenance-policy TERMINATE); fi
  HW=("${ACCEL[@]}" "${POLICY[@]}"
      --image-project deeplearning-platform-release --image-family "$FAMILY" --metadata install-nvidia-driver=True)
else
  HW=(--machine-type e2-standard-8 --image-project ubuntu-os-cloud --image-family ubuntu-2204-lts)
fi
# GPUs are often out of stock in one zone: try each until one has capacity
EXISTING=$(gcloud compute instances list --filter "name=$NAME" --format "value(zone.basename())")
if [ -n "$EXISTING" ]; then ZONE=$EXISTING; else
  for Z in $ZONE ${ZONES:-us-central1-b us-central1-c us-central1-f us-east4-a us-east4-b us-east4-c us-east1-c us-east1-d us-west1-a us-west1-b us-west4-a us-west4-c}; do
    if gcloud compute instances create "$NAME" --zone "$Z" "${HW[@]}" --boot-disk-size 100GB --tags http-server; then
      ZONE=$Z; break; fi
    echo "no capacity in $Z, trying the next zone"
  done
  gcloud compute instances describe "$NAME" --zone "$ZONE" >/dev/null || { echo "no zone had capacity"; exit 1; }
fi
echo "VM in $ZONE"
gcloud compute firewall-rules describe allow-http-80 >/dev/null 2>&1 ||
  gcloud compute firewall-rules create allow-http-80 --allow tcp:80 --target-tags http-server
until gcloud compute ssh "$NAME" --zone "$ZONE" --quiet --command true >/dev/null 2>&1; do echo "waiting for ssh..."; sleep 10; done

# code and indexes only: no .env, no vaults
COPYFILE_DISABLE=1 tar czf /tmp/second-brain.tgz Dockerfile requirements.txt app.py build_data.sh sb static \
  data/notes.bm25 data/notes.emb.npy data/notes.ids.json data/notes.jsonl data/sections.jsonl data/edges.jsonl
gcloud compute scp /tmp/second-brain.tgz "$NAME":second-brain.tgz --zone "$ZONE" --quiet

gcloud compute ssh "$NAME" --zone "$ZONE" --quiet --command "bash -s" <<EOF
set -e
mkdir -p ~/sb && tar xzf ~/second-brain.tgz -C ~/sb
if [ "$GPU" != 0 ]; then
  for i in \$(seq 60); do nvidia-smi >/dev/null 2>&1 && break; echo "waiting for the GPU driver..."; sleep 10; done
fi
command -v docker >/dev/null || curl -fsSL https://get.docker.com | sudo sh
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama && sudo systemctl restart ollama && sleep 3
ollama pull $MODEL
cd ~/sb && sudo docker build -t second-brain .
sudo docker rm -f second-brain >/dev/null 2>&1 || true
# limits are for load here, not money: the model is ours. Graders may share one campus IP, so keep them high.
sudo docker run -d --name second-brain --restart always --network host -v ~/sb/data:/app/data \
  -e PORT=80 -e LLM_URL=http://localhost:11434 -e LLM_MODEL=$MODEL -e LLM_THINK=$THINK \
  -e PER_IP_HOUR=300 -e DAILY_ANSWERS=20000 second-brain
EOF

IP=$(gcloud compute instances describe "$NAME" --zone "$ZONE" --format 'get(networkInterfaces[0].accessConfigs[0].natIP)')
echo "Up at http://$IP/  (the first answer loads the model into memory, ~10-20 s)"
