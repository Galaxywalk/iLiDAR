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

typedef struct {
    float4 clipSpacePosition [[position]];
    float2 coor;
    float pSize [[point_size]];
    float depth;
    half4 color;
} ParticleVertexInOut;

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

fragment half4 planeFragmentShaderDepth(
    ColorInOut in [[stage_in]],
    texture2d<float, access::sample> textureDepth [[texture(0)]],
    constant float &minDepth [[buffer(0)]],
    constant float &maxDepth [[buffer(1)]]
) {
    constexpr sampler depthSampler(address::clamp_to_edge, filter::nearest);
    float depth = textureDepth.sample(depthSampler, in.texCoord).r;
    float span = max(maxDepth - minDepth, 0.001f);
    if (!isfinite(depth) || depth <= 0.0f || depth < minDepth || depth > maxDepth) {
        return half4(0.0h);
    }
    float normalized = clamp((depth - minDepth) / span, 0.001f, 1.0f);
    return getJetColorsFromNormalizedVal(half(normalized));
}

fragment half4 planeFragmentShaderColor(
    ColorInOut in [[stage_in]],
    texture2d<half> colorYtexture [[texture(0)]],
    texture2d<half> colorCbCrtexture [[texture(1)]]
) {
    constexpr sampler textureSampler(mag_filter::linear, min_filter::linear);
    half y = colorYtexture.sample(textureSampler, in.texCoord).r;
    half2 uv = colorCbCrtexture.sample(textureSampler, in.texCoord).rg - half2(0.5h, 0.5h);
    return half4(
        y + 1.402h * uv.y,
        y - 0.7141h * uv.y - 0.3441h * uv.x,
        y + 1.772h * uv.x,
        1.0h
    );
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

vertex ParticleVertexInOut pointCloudVertexShader(
    uint vertexID [[vertex_id]],
    texture2d<float, access::read> depthTexture [[texture(0)]],
    constant float4x4 &viewMatrix [[buffer(0)]],
    constant float3x3 &cameraIntrinsics [[buffer(1)]],
    texture2d<half> colorYtexture [[texture(1)]],
    texture2d<half> colorCbCrtexture [[texture(2)]]
) {
    ParticleVertexInOut out;
    uint width = depthTexture.get_width();
    uint height = depthTexture.get_height();
    uint2 pos = uint2(vertexID % width, vertexID / width);

    float rawMeters = depthTexture.read(pos).x;
    float depthMM = isfinite(rawMeters) ? (rawMeters * 1000.0f) : -1.0f;

    float xrw = ((float)pos.x - cameraIntrinsics[2][0]) * depthMM / cameraIntrinsics[0][0];
    float yrw = ((float)pos.y - cameraIntrinsics[2][1]) * depthMM / cameraIntrinsics[1][1];
    float4 xyzw = float4(xrw, yrw, depthMM, 1.0f);

    constexpr sampler textureSampler(mag_filter::linear, min_filter::linear);
    out.coor = float2(pos.x / max(float(width - 1), 1.0f), pos.y / max(float(height - 1), 1.0f));
    half y = colorYtexture.sample(textureSampler, out.coor).r;
    half2 uv = colorCbCrtexture.sample(textureSampler, out.coor).rg - half2(0.5h, 0.5h);

    out.color = half4(
        clamp(y + 1.402h * uv.y, 0.0h, 1.0h),
        clamp(y - 0.7141h * uv.y - 0.3441h * uv.x, 0.0h, 1.0h),
        clamp(y + 1.772h * uv.x, 0.0h, 1.0h),
        1.0h
    );
    out.clipSpacePosition = viewMatrix * xyzw;
    out.depth = depthMM;
    out.pSize = 5.0f;
    return out;
}

fragment half4 pointCloudFragmentShader(
    ParticleVertexInOut in [[stage_in]],
    constant float &minDepth [[buffer(0)]],
    constant float &maxDepth [[buffer(1)]]
) {
    float depthMeters = in.depth * 0.001f;
    if (!isfinite(depthMeters) || depthMeters < max(0.02f, minDepth) || depthMeters > maxDepth) {
        discard_fragment();
    }
    return in.color;
}
