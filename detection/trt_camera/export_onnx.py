"""Run on the development computer with Ultralytics 8.4.0."""
import torch
import onnx
from ultralytics import YOLO


def main():
    net = YOLO("yolo26s.pt").model.float().eval()
    net.fuse()
    head = net.model[-1]
    assert head.end2end and head.nc == 80
    # Keep decoded one-to-one COCO predictions; avoid TopK/GatherElements on TRT 8.0.
    head.export = True
    head.format = "onnx"
    head.postprocess = lambda predictions: predictions
    image = torch.zeros(1, 3, 384, 512)
    with torch.no_grad():
        assert net(image).shape == (1, 4032, 84)
        torch.onnx.export(net, image, "road.onnx", input_names=["images"],
                          output_names=["predictions"], opset_version=12,
                          do_constant_folding=True, dynamo=False)
    onnx.checker.check_model("road.onnx")


if __name__ == "__main__":
    main()
