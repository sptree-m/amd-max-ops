"""Analytic operation estimate for the built-in architecture, not measured NPU TOPS."""
from .design import Design

def estimate(spec, lut_views=1, fps=30, peak_tops=3, utilization=.5):
    if not 1<=lut_views<=8 or fps<=0 or peak_tops<=0 or not 0<utilization<=1:raise ValueError("Invalid budget")
    h=(spec.image_h+spec.stride-1)//spec.stride;w=(spec.image_w+spec.stride-1)//spec.stride
    c=spec.width;k=spec.kernel**2;area=spec.bev_h*spec.bev_w
    enc=spec.cameras*h*w*k*(3*c+(spec.encoder_blocks-1)*c*c)
    bev=area*k*c*c*spec.bev_blocks
    heads=area*c*(spec.classes+1)
    mac=enc+bev+heads
    # Conv biases and activations plus multiply and sum over projected views.
    extras=2*(spec.cameras*h*w*c*spec.encoder_blocks+area*c*spec.bev_blocks)+area*(spec.classes+2)+area*c*(2*lut_views-1)
    ops=2*mac+extras
    cap=peak_tops*1e12*utilization/fps
    return {"macs":mac,"ops_per_frame":ops,"gops_per_frame":ops/1e9,"required_tops_at_fps":ops*fps/1e12,"budget_ops_per_frame":cap,"pass":ops<=cap,
            "fps":fps,"peak_tops":peak_tops,"utilization_assumption":utilization,"lut_views":lut_views,
            "estimate_kind":"analytic_conv_and_projection_arithmetic_excludes_data_movement"}
