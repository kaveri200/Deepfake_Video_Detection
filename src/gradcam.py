import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path
from tensorflow.keras.models import Model

def get_last_conv_layer_name(model):
    # Try common candidates for Xception
    candidate_names = ['block14_sepconv2', 'block14_sepconv2_act', 'block13_sepconv2']
    for name in candidate_names:
        try:
            _ = model.get_layer(name)
            return name
        except Exception:
            continue
    # fallback: find last Conv2D/SeparableConv2D layer
    for layer in reversed(model.layers):
        if 'conv' in layer.name or 'sepconv' in layer.name or 'conv2d' in layer.name:
            return layer.name
    raise RuntimeError("Could not find a conv layer")

def make_gradcam_heatmap(img_array, model, last_conv_layer_name=None):
    """
    img_array: numpy array shaped (1, H, W, 3) preprocessed with xception.preprocess_input
    model: loaded keras model
    returns: heatmap (H, W) normalized 0..1
    """
    if last_conv_layer_name is None:
        last_conv_layer_name = get_last_conv_layer_name(model)

    grad_model = Model([model.inputs], [model.get_layer(last_conv_layer_name).output, model.output])

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(tf.convert_to_tensor(img_array))
        loss = preds[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.zeros(shape=(conv_outputs.shape[0], conv_outputs.shape[1]), dtype=tf.float32)
    # Weighted sum of feature maps
    for i in range(conv_outputs.shape[-1]):
        heatmap += pooled_grads[i] * conv_outputs[:, :, i]
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    return heatmap

def overlay_heatmap_on_image(orig_img, heatmap, alpha=0.4):
    """
    orig_img: uint8 HxW3 RGB
    heatmap: HxW float 0..1
    """
    heatmap = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    superimposed = heatmap_color * alpha + orig_img
    superimposed = np.clip(superimposed / superimposed.max() * 255, 0, 255).astype('uint8')
    return superimposed
