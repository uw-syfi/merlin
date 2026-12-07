"""Fill GENERATED_* placeholders in flashnext/neuron/ops/qsa.md from logs (run after summarize_qsa)."""
import subprocess, sys
md = "flashnext/neuron/ops/qsa.md"
s = open(md).read()
corr = open("logs/qsa/correctness_table.md").read().strip()
timing = subprocess.run([sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.neuron.bench.summarize_qsa"], capture_output=True, text=True,
                        check=True).stdout.strip()
s = s.replace("GENERATED_CORRECTNESS", corr).replace("GENERATED_TIMING", timing)
open(md, "w").write(s)
print("filled", md)
