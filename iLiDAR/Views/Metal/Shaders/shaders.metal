#include <metal_stdlib>
using namespace metal;

typedef struct {
    float2 position [[attribute(0)]];
    float2 texCoord [[attribute(1)]];
} Vertex;

typedef struct {
    float4 position [[position]];
    float2 texCoord;
} ColorInOut;

vertex ColorInOut planeVertexShader(Vertex in [[stage_in]]) {
    ColorInOut out;
    out.position = float4(in.position, 0.0f, 1.0f);
    out.texCoord = in.texCoord;
    return out;
}

static half4 getJetColorsFromNormalizedVal(half val) {
    if (val <= 0.0h) {
        return half4(0.0h);
    }
    half4 res;
    res.r = 1.5h - fabs(4.0h * val - 3.0h);
    res.g = 1.5h - fabs(4.0h * val - 2.0h);
    res.b = 1.5h - fabs(4.0h * val - 1.0h);
    res.a = 1.0h;
    return clamp(res, 0.0h, 1.0h);
}

fragment half4 planeFragmentShaderRGBDOverlay(
    ColorInOut in [[stage_in]],
    texture2d<half> colorYtexture [[texture(0)]],
    texture2d<half> colorCbCrtexture [[texture(1)]],
    texture2d<float, access::sample> textureDepth [[texture(2)]],
    constant float &minDepth [[buffer(0)]],
    constant float &maxDepth [[buffer(1)]],
    constant float &depthAlpha [[buffer(2)]]
) {
    constexpr sampler colorSampler(mag_filter::linear, min_filter::linear);
    constexpr sampler depthSampler(address::clamp_to_edge, filter::nearest);

    half y = colorYtexture.sample(colorSampler, in.texCoord).r;
    half2 uv = colorCbCrtexture.sample(colorSampler, in.texCoord).rg - half2(0.5h, 0.5h);
    half3 rgb = clamp(
        half3(
            y + 1.402h * uv.y,
            y - 0.7141h * uv.y - 0.3441h * uv.x,
            y + 1.772h * uv.x
        ),
        0.0h,
        1.0h
    );

    float depth = textureDepth.sample(depthSampler, in.texCoord).r;
    float span = max(maxDepth - minDepth, 0.001f);
    if (depthAlpha > 0.001f && isfinite(depth) && depth > 0.0f && depth >= minDepth && depth <= maxDepth) {
        float normalized = clamp((depth - minDepth) / span, 0.001f, 1.0f);
        half4 jet = getJetColorsFromNormalizedVal(half(normalized));
        rgb = mix(rgb, jet.rgb, half(depthAlpha));
    }
    return half4(rgb, 1.0h);
}
