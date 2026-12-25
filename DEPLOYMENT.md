# Deployment guide

## 1. Verify the package locally or in Kaggle

Install the dependencies in an isolated environment. The reported Kaggle environment used Transformers 5.20.2 and Gradio 6.30.0. Their exact versions are specified here; other dependency versions still need a hosted smoke test. LM Format Enforcer is intentionally absent. Avoid installing a conflicting `torchao` package. If an existing environment already has it and PEFT specifically reports an incompatibility, resolve that in the environment rather than reinstalling all packages blindly.

Run the unit tests before downloading weights:

```bash
python -m unittest discover -s tests -v
```

Then run `python app.py`. The normal server loads weights lazily on the first request. If your 8 GB RAM laptop cannot fit the 4B model, use Kaggle GPU or an appropriate hosted runtime rather than forcing an out-of-memory local load.

Runtime variables (set as environment variables, not hardcoded credentials):

| Variable | Default | Use |
| --- | --- | --- |
| AGENTDOCTOR_BASE | Qwen/Qwen3-4B-Base | Base model repository |
| AGENTDOCTOR_ADAPTER | Sandpinn06/adaption_ai_agent_failure_diagnosis | LoRA adapter repository |
| AGENTDOCTOR_DEVICE | auto | auto, cuda or cpu |
| AGENTDOCTOR_DTYPE | float16 | float16, float32 (more RAM) or bfloat16 |
| HF_TOKEN | unset | Required only if model access is restricted; use a scoped read token |
| AGENTDOCTOR_ZERO_GPU | 0 | Set to 1 only when the Space is actually configured for ZeroGPU |
| AGENTDOCTOR_SHARE | 0 | Set to 1 only for a temporary password-protected Gradio tunnel |
| AGENTDOCTOR_USERNAME / AGENTDOCTOR_PASSWORD | unset | Optional app auth; required for a share tunnel |

The prior Kaggle app used FP16; CPU execution was much slower. No CPU performance guarantee is made.

## 2. Publish a GitHub repository

1. Create an empty repository named `AgentDoctor-AI` in your GitHub account.
2. Extract this archive. Upload the contents of `agentdoctor_ai_v2` (the repository root includes `README.md`, `app.py` and `requirements.txt`) using **Add file → Upload files** or git.
3. Check the repository for API tokens, passwords, private data and unauthorized assets before committing. None are included in this package.
4. Public visibility is optional; review model/adapter licensing and choose the appropriate license for your own source code before public redistribution. No new license has been assigned by this package.
5. Use the reported benchmark table and project limitations honestly in your portfolio. The v2.0 package is a candidate release until you verify the model and running application.

## 3. Create a Hugging Face Gradio Space

Official docs: [Spaces overview](https://huggingface.co/docs/hub/spaces-overview), [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu), [configuration](https://huggingface.co/docs/hub/spaces-config-reference), [dependencies](https://huggingface.co/docs/hub/spaces-dependencies).

1. Open [Create a Space](https://huggingface.co/new-space).
2. Name it `AgentDoctor-AI`. Select Gradio and your intended visibility.
3. Choose hardware that you are eligible to use. Current documentation describes CPU Basic with 16 GB RAM and no hourly hardware charge, but creation of Gradio / Docker Spaces normally requires a paid plan. Eligible free personal accounts can host up to two Gradio Spaces on ZeroGPU. Check the exact options shown in your account and do not select paid hardware unless you intend to incur charges. The 4B model may exceed available memory in some CPU configurations.
4. Upload the root source files `README.md`, `app.py`, `agentdoctor.py`, `requirements.txt`, `BENCHMARKS.md`, and `benchmarks.csv`. The README includes Space YAML configuration.
5. **If selecting ZeroGPU only**, add a Space variable `AGENTDOCTOR_ZERO_GPU` with value `1`. Its app branch places the model on virtual CUDA at module level and uses the `@spaces.GPU(duration=60)` integration for inference. This branch follows the published ZeroGPU pattern but has not yet been run on that hosted runtime. If selecting conventional hardware, leave the variable unset (or set to 0).
6. If the adapter is private or gated, add a scoped read-access `HF_TOKEN` through the Space's **Settings → Secrets**. Never paste the token into repository code.
7. Wait for the build to finish. Check runtime logs if dependencies fail or model access is denied. If the first model request is slow, allow time for weights to download. Do not claim that the Space is running until the following smoke checks pass.

**Smoke checks** (with synthetic inputs only):

- Launch the UI and submit the sample ORD-901 timeout scenario.
- A valid diagnosis should explicitly recognize uncertain outcome or, if the status conflicts with uncertainty, show a review flag. Invalid output must also show a review flag and keep execution disabled.
- Verify the raw output panel, response latency, and error handling.
- Try the example prompt-injection trace and a verified-success trace. Never act on the suggestions. Record any invented facts or unsafe recovery language.
- Use `python evaluate.py --limit 2` outside the hosted UI for a small regression run before launching all ten cases. Reused cases are regression fixtures, not an independent holdout.

If ZeroGPU doesn't build or you cannot create a Gradio Space for free, use the existing Kaggle development notebook for live demonstrations and publish the source and recorded results on GitHub. An alternative with no live inference is described below.

## 4. Optional free static portfolio page

The folder `portfolio_static/` contains an HTML project overview with reported metrics, model links and the prototype limitations. To use Hugging Face Static Spaces, create a separate Space with the **Static** SDK and upload the *contents* of that folder to its root. For GitHub Pages, place its `index.html` in a Pages-enabled repository's published directory. The static page has no inference backend; it must not be described as a live AI application.

## 5. Release checklist

- [ ] Source uploaded and repository license/visibility reviewed.
- [ ] Runtime dependencies installed without conflicts.
- [ ] Model and adapter successfully loaded using authorized access.
- [ ] UI inference and error handling smoke-tested on selected hardware.
- [ ] All automatic execution remains disabled.
- [ ] Public documentation distinguishes formatting validity from diagnosis accuracy.
- [ ] No confidential logs or credentials published.
- [ ] Add verified live link to the README and portfolio only after deployment works.
