"""Original two-stage CBMNet losses; no teacher network or perceptual model."""
from torch.nn import functional as F
from .warp import backward_warp


def charbonnier(pred, target):
    return ((pred.float()-target.float()).square()+1e-6).sqrt().mean()


def image_loss(predictions, target):
    loss = target.new_zeros(())
    for level, weight in enumerate((1.0, 0.1, 0.1)):
        if level:
            target = F.avg_pool2d(target, 2, 2)
        loss = loss + weight*charbonnier(predictions[level], target)
    return loss


def smoothness(flow, image):
    dx = flow[..., :, 1:]-flow[..., :, :-1]
    dy = flow[..., 1:, :]-flow[..., :-1, :]
    wx = (-10*(image[..., :, 1:]-image[..., :, :-1]).abs().mean(1, keepdim=True)).exp()
    wy = (-10*(image[..., 1:, :]-image[..., :-1, :]).abs().mean(1, keepdim=True)).exp()
    dxx = dx[..., :, 1:]-dx[..., :, :-1]
    dyy = dy[..., 1:, :]-dy[..., :-1, :]
    return ((wx[..., :, 1:]*dxx.abs()).mean()+(wy[..., 1:, :]*dyy.abs()).mean())/2


def flow_loss(flows, image0, image1, target, smoothness_weight=10.0):
    flow0, flow1 = flows['flow_t0_dict'][0], flows['flow_t1_dict'][0]
    warp0 = backward_warp(image0, flow0, True, 0.999)
    warp1 = backward_warp(image1, flow1, True, 0.999)
    photo = charbonnier(warp0, target)+charbonnier(warp1, target)
    regularizer = smoothness(flow0/20.0, target)+smoothness(flow1/20.0, target)
    return photo+smoothness_weight*regularizer, photo, regularizer
