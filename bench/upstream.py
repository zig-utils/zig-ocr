"""Optional reference recognizers for the fixed-region scan benchmark."""
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def tesseract(model, raw=False):
    import tesserocr as tess

    model = Path(model).resolve(strict=True)
    if model.suffix != ".traineddata":
        raise ValueError("Expected a .traineddata file")
    mode = tess.PSM.RAW_LINE if raw else tess.PSM.SINGLE_LINE
    with tess.PyTessBaseAPI(path=str(model.parent), lang=model.stem,
                            oem=tess.OEM.LSTM_ONLY, psm=mode) as api:
        def predict(image):
            api.SetImage(image)
            # GetUTF8Text appends a line terminator to a recognized line.
            # Keep all spaces, punctuation and case in the transcription.
            return api.GetUTF8Text().removesuffix("\n")

        yield predict


@contextmanager
def kraken(model):
    import torch
    from kraken.configs import RecognitionInferenceConfig
    from kraken.containers import BBoxLine, Segmentation
    from kraken.tasks import RecognitionTaskModel

    task = RecognitionTaskModel.load_model(str(model))
    config = task.resolve_config(RecognitionInferenceConfig(
        accelerator="cpu", precision="32-true", batch_size=1, num_line_workers=0))
    task.net.prepare_for_inference(config)

    @torch.inference_mode()
    def predict(image):
        # Same full-image box as the Kraken CLI's --no-segmentation mode.
        bounds = Segmentation(type="bbox", text_direction=config.text_direction,
                              imagename="crop.png", script_detection=False,
                              lines=[BBoxLine(id="line", bbox=(0, 0, *image.size))])
        record, = task.net.predict(im=image, segmentation=bounds)
        return record.prediction

    yield predict
