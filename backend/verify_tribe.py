from pathlib import Path
import time, torch
from tribev2.demo_utils import TribeModel, download_file
assert torch.cuda.is_available(), "CUDA required for real TRIBE check"
print("CUDA:", torch.cuda.get_device_name(0))
cache = Path("./cache"); cache.mkdir(exist_ok=True)
t0 = time.time()
model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=cache)
print("loaded", type(model).__name__, "seconds", round(time.time()-t0, 1))
print("inner", type(model.model).__name__, "params", sum(p.numel() for p in model.model.parameters()))
video = cache / "sintel.mp4"
download_file("https://download.blender.org/durian/trailer/sintel_trailer-480p.mp4", video)
df = model.get_events_dataframe(video_path=video)
preds, segs = model.predict(events=df)
print("preds", preds.shape, "mean", float(preds.mean()), "max", float(preds.max()))
