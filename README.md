# Invoice retrieval with SIE

Who issued invoice **INV-4471**, and how much is due? One line names the
issuer. A second gives the amount. A cafeteria notice tests whether the
retriever can leave unrelated text out of the answer.

One [Superlinked Inference Engine](https://github.com/superlinked/sie)
client runs the entire example. A CPU run shows the embeddings' shape,
ranked evidence and labeled spans. Add `--generate` to get a one-sentence
answer and token counts from Qwen.

![One SIE client embeds three passages, scores their original text, extracts two invoice spans and combines the top two passages for optional generation.](docs/architecture.svg)

## Run on a CPU

Use Python 3.12 on Linux, including Ubuntu under WSL. Run the following
commands in the project directory. The first model requests download public
weights and can take several minutes. Allow several gigabytes for packages
and the model cache. The server binds to loopback.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu torchvision==0.24.1+cpu
python -m pip install 'sie-server[local]==0.15.0'
sie-server serve --host 127.0.0.1 --port 8080 --device cpu --no-remote-serving \
  --models sentence-transformers/all-MiniLM-L6-v2,cross-encoder/ms-marco-MiniLM-L-6-v2,urchade/gliner_multi-v2.1
```

In a second terminal, from the same directory:

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8080/readyz
python invoice.py
```

If you already have a suitable server, install just `requirements.txt` in a
client environment and pass its address with `--url`. For an authenticated
endpoint set `SIE_BASE_URL` to the same origin and supply `SIE_API_KEY` in
the environment. Keep keys out of files and URLs.

## Read the evidence

| Call | Model | What to look for in the example |
| --- | --- | --- |
| `encode` | all-MiniLM-L6-v2 | Three dense vectors, each with 384 components. The report keeps the shape. |
| `score` | ms-marco-MiniLM-L-6-v2 | The invoice ranks first, followed by the terms and then the menu. Higher logits indicate greater relevance. |
| `extract` | gliner_multi-v2.1 | The top passage contains **Northwind Logistics** and **14 March 2026**. The amount is absent from that passage. |
| `generate` | Qwen3-0.6B | The top two texts contain both the issuer and **$18,240**. The menu stays out of the prompt. |

The cross-encoder reads every original passage with the question. The
embeddings illustrate a different output type and do not determine the
ranking. The diagram uses logits from a CPU run rounded to three decimals
and shows an illustrative answer for the optional generation step.
A rank of zero means first place. The `item_id` is a string holding the
original zero-based index. Entity offsets use a half-open interval in that
passage. For example, slicing the invoice at `[31:50]` yields the issuer.

The CPU run returns `"generation": null`. An amount missing from the
extracted spans is expected. Generation uses the two ranked passages directly
so it can still answer both parts of the question.

## Add generation on an NVIDIA GPU

Use a single SIE endpoint with all four models available. If you already have
one, run `python invoice.py --url http://127.0.0.1:8080 --generate`, adjusting
the address as needed.

For a local setup, SIE 0.15.0 ships the [SGLang generation
worker](https://github.com/superlinked/sie#quickstart) separately. The
following Linux example puts it behind the CPU server using SIE's
[upstream routing](https://github.com/superlinked/sie/blob/main/packages/sie_server/REMOTE_BACKENDS.md).
Both processes must be able to reach the same loopback interface. The client
still calls one URL. Only generation goes to the worker. This arrangement
demonstrates request routing and does not measure GPU savings.

Stop the CPU-only server with Ctrl+C. With the virtual environment active
and Docker configured for NVIDIA GPUs, start the worker and the front server
from one shell. Allow room for the large CUDA image and a separate model
cache in the container. The worker's key lasts for this session.

```bash
export SIE_QWEN_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
SIE_AUTH_TOKEN="$SIE_QWEN_KEY" docker run -d --rm --name invoice-qwen \
  --gpus all --shm-size=2g -p 127.0.0.1:18744:8080 -e SIE_AUTH_TOKEN \
  ghcr.io/superlinked/sie-server:v0.15.0-cuda12-sglang

catalog=$(python -c 'from pathlib import Path; import sie_server; print(Path(sie_server.__file__).parent / "models")')
mkdir -p models
cp "$catalog"/sentence-transformers__all-MiniLM-L6-v2.yaml \
   "$catalog"/cross-encoder__ms-marco-MiniLM-L-6-v2.yaml \
   "$catalog"/urchade__gliner_multi-v2.1.yaml \
   serving/Qwen__Qwen3-0.6B.yaml models/
sie-server serve --host 127.0.0.1 --port 8080 --device cpu \
  --models-dir models --upstreams-file serving/upstreams.yaml
```

Wait for both readiness probes in the second terminal before requesting an answer.

```bash
curl -fsS http://127.0.0.1:18744/readyz
curl -fsS http://127.0.0.1:8080/readyz
python invoice.py --generate
```

On one run with SIE 0.15.0 and an RTX 4080 SUPER, the response was
“Northwind Logistics issued the invoice, and the amount due is $18,240.”
The worker reported 91 prompt tokens and 21 completion tokens. Wording and
token counts can vary.

Readiness confirms that a process can accept requests. Qwen loads on demand.
During that first load the worker can return HTTP 503 while the SDK retries.
Check `docker logs invoice-qwen` for progress.

The native `generate` call continues raw text. The prompt includes Qwen's
non-thinking chat format and allows 64 new tokens. Check the answer against
the two cited items. A completed model response can still be wrong. A blank
or truncated response fails the run. Stop the front server with Ctrl+C,
then run `docker stop invoice-qwen` and `unset SIE_QWEN_KEY` in the original
shell.

## Try another case

Copy `invoice.json`, move the cafeteria sentence to the front, and run
`python invoice.py --input my-case.json`. The top passage's ID should change
while the issuer stays the same. Use short, trusted passages from one invoice.
The program has no document grouping or defense against instructions embedded
in text. With only one candidate it supplies just that passage to Qwen.

## Code map

- [invoice.json](invoice.json) supplies the question and ordered list of passages.
- [invoice.py](invoice.py) checks readiness, calls the SDK, resolves ranks back to text, validates offsets and prints JSON.
- [serving/Qwen__Qwen3-0.6B.yaml](serving/Qwen__Qwen3-0.6B.yaml) maps the generation model to the SIE worker named `qwen`.
- [serving/upstreams.yaml](serving/upstreams.yaml) gives that worker's loopback address, key variable and concurrency limits.
- [test_invoice.py](test_invoice.py) uses the installed SDK's method signatures with offline test doubles. It checks reordered results, malformed rankings, missing fields, answer context and failure handling.
- [requirements.txt](requirements.txt) pins the client. The server and GPU image are needed only for live calls.
