use super::{
    pipelines::MeshletPipelines,
    resource_manager::{MeshletViewBindGroups, MeshletViewResources, ResourceManager},
};
use crate::{LightEntity, ShadowView};
use bevy_color::LinearRgba;
use bevy_core_pipeline::prepass::PreviousViewUniformOffset;
use bevy_ecs::prelude::*;
use bevy_math::UVec2;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_resource::*,
    renderer::{RenderContext, ViewQuery},
    view::{ViewDepthStencilTexture, ViewUniformOffset},
};

///
/// Rasterize meshlets into a depth buffer, and optional visibility buffer + material depth buffer for shading passes.
// TODO: Each BVH level of the first culling pass still needs its own compute pass, see `cull_and_raster`
pub fn meshlet_visibility_buffer_raster(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewDepthStencilTexture,
        &ViewUniformOffset,
        &PreviousViewUniformOffset,
        &MeshletViewBindGroups,
        &MeshletViewResources,
    )>,
    view_light_query: Query<(
        &ShadowView,
        &LightEntity,
        &ViewUniformOffset,
        &PreviousViewUniformOffset,
        &MeshletViewBindGroups,
        &MeshletViewResources,
    )>,
    resource_manager: Res<ResourceManager>,
    mut ctx: RenderContext,
) {
    let (
        camera,
        view_depth,
        view_offset,
        previous_view_offset,
        meshlet_view_bind_groups,
        meshlet_view_resources,
    ) = view.into_inner();

    let Some((
        clear_visibility_buffer_pipeline,
        clear_visibility_buffer_shadow_view_pipeline,
        first_instance_cull_pipeline,
        second_instance_cull_pipeline,
        first_bvh_cull_pipeline,
        second_bvh_cull_pipeline,
        first_meshlet_cull_pipeline,
        second_meshlet_cull_pipeline,
        downsample_depth_first_pipeline,
        downsample_depth_second_pipeline,
        downsample_depth_first_shadow_view_pipeline,
        downsample_depth_second_shadow_view_pipeline,
        visibility_buffer_software_raster_pipeline,
        visibility_buffer_software_raster_shadow_view_pipeline,
        visibility_buffer_hardware_raster_pipeline,
        visibility_buffer_hardware_raster_shadow_view_pipeline,
        visibility_buffer_hardware_raster_shadow_view_unclipped_pipeline,
        resolve_depth_pipeline,
        resolve_depth_shadow_view_pipeline,
        resolve_material_depth_pipeline,
        remap_1d_to_2d_dispatch_pipeline,
        fill_counts_pipeline,
    )) = MeshletPipelines::get(world)
    else {
        return;
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    ctx.command_encoder()
        .push_debug_group("meshlet_visibility_buffer_raster");
    let time_span =
        diagnostics.time_span(ctx.command_encoder(), "meshlet_visibility_buffer_raster");

    ctx.command_encoder().clear_buffer(
        &resource_manager.visibility_buffer_raster_cluster_prev_counts,
        0,
        None,
    );
    resource_manager.reset_view_buffers(ctx.command_encoder(), meshlet_view_resources);

    let pipelines = ViewPipelines {
        clear_visibility_buffer: clear_visibility_buffer_pipeline,
        first_instance_cull: first_instance_cull_pipeline,
        second_instance_cull: second_instance_cull_pipeline,
        first_bvh_cull: first_bvh_cull_pipeline,
        second_bvh_cull: second_bvh_cull_pipeline,
        first_meshlet_cull: first_meshlet_cull_pipeline,
        second_meshlet_cull: second_meshlet_cull_pipeline,
        downsample_depth_first: downsample_depth_first_pipeline,
        downsample_depth_second: downsample_depth_second_pipeline,
        software_raster: visibility_buffer_software_raster_pipeline,
        hardware_raster: visibility_buffer_hardware_raster_pipeline,
        fill_counts: fill_counts_pipeline,
        remap_1d_to_2d_dispatch: remap_1d_to_2d_dispatch_pipeline,
    };

    cull_and_raster(
        &mut ctx,
        meshlet_view_bind_groups,
        meshlet_view_resources,
        view_offset,
        previous_view_offset,
        &pipelines,
        Some(camera),
    );
    resolve_depth(
        &mut ctx,
        view_depth.get_attachment(StoreOp::Store),
        meshlet_view_bind_groups,
        resolve_depth_pipeline,
        camera,
    );
    resolve_material_depth(
        &mut ctx,
        meshlet_view_resources,
        meshlet_view_bind_groups,
        resolve_material_depth_pipeline,
        camera,
    );
    ctx.command_encoder().pop_debug_group();
    time_span.end(ctx.command_encoder());

    for (
        shadow_view,
        light_type,
        view_offset,
        previous_view_offset,
        meshlet_view_bind_groups,
        meshlet_view_resources,
    ) in view_light_query.iter()
    {
        let shadow_view_pipelines = ViewPipelines {
            clear_visibility_buffer: clear_visibility_buffer_shadow_view_pipeline,
            downsample_depth_first: downsample_depth_first_shadow_view_pipeline,
            downsample_depth_second: downsample_depth_second_shadow_view_pipeline,
            software_raster: visibility_buffer_software_raster_shadow_view_pipeline,
            hardware_raster: if let LightEntity::Directional { .. } = light_type {
                visibility_buffer_hardware_raster_shadow_view_unclipped_pipeline
            } else {
                visibility_buffer_hardware_raster_shadow_view_pipeline
            },
            ..pipelines
        };

        ctx.command_encoder().push_debug_group(&format!(
            "meshlet_visibility_buffer_raster: {}",
            shadow_view.pass_name
        ));
        let time_span_shadow =
            diagnostics.time_span(ctx.command_encoder(), shadow_view.pass_name.clone());

        resource_manager.reset_view_buffers(ctx.command_encoder(), meshlet_view_resources);

        cull_and_raster(
            &mut ctx,
            meshlet_view_bind_groups,
            meshlet_view_resources,
            view_offset,
            previous_view_offset,
            &shadow_view_pipelines,
            None,
        );
        resolve_depth(
            &mut ctx,
            shadow_view.depth_attachment.get_attachment(StoreOp::Store),
            meshlet_view_bind_groups,
            resolve_depth_shadow_view_pipeline,
            camera,
        );
        ctx.command_encoder().pop_debug_group();
        time_span_shadow.end(ctx.command_encoder());
    }
}

/// The pipelines used to cull and rasterize meshlets for a single view.
#[derive(Clone, Copy)]
struct ViewPipelines<'a> {
    clear_visibility_buffer: &'a ComputePipeline,
    first_instance_cull: &'a ComputePipeline,
    second_instance_cull: &'a ComputePipeline,
    first_bvh_cull: &'a ComputePipeline,
    second_bvh_cull: &'a ComputePipeline,
    first_meshlet_cull: &'a ComputePipeline,
    second_meshlet_cull: &'a ComputePipeline,
    downsample_depth_first: &'a ComputePipeline,
    downsample_depth_second: &'a ComputePipeline,
    software_raster: &'a ComputePipeline,
    hardware_raster: &'a RenderPipeline,
    fill_counts: &'a ComputePipeline,
    remap_1d_to_2d_dispatch: Option<&'a ComputePipeline>,
}

/// Two-pass occlusion culls and rasterizes meshlets into a view's visibility buffer, and then
/// builds the view's depth pyramid from it.
///
/// Beginning a pass is expensive, so consecutive compute dispatches share a compute pass. A new
/// pass is only begun where something forces it: a render pass, or a command that can't be
/// encoded inside of a pass.
fn cull_and_raster(
    ctx: &mut RenderContext,
    bind_groups: &MeshletViewBindGroups,
    resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    previous_view_offset: &PreviousViewUniformOffset,
    pipelines: &ViewPipelines,
    camera: Option<&ExtractedCamera>,
) {
    let rightmost_slot = resources.rightmost_slot;

    // First pass: cull using the previous frame's depth pyramid, and rasterize what's left.
    let mut pass = begin_compute_pass(ctx, "meshlet_first_cull");
    clear_visibility_buffer(
        &mut pass,
        &bind_groups.clear_visibility_buffer,
        pipelines.clear_visibility_buffer,
        resources.view_size,
    );

    set_cull_state(
        &mut pass,
        &bind_groups.first_instance_cull,
        view_offset,
        previous_view_offset,
        pipelines.first_instance_cull,
        &[resources.scene_instance_count],
    );
    pass.dispatch_workgroups(resources.scene_instance_count.div_ceil(128), 1, 1);

    let mut ping = true;
    for _ in 0..resources.max_bvh_depth {
        set_cull_state(
            &mut pass,
            if ping {
                &bind_groups.first_bvh_cull_ping
            } else {
                &bind_groups.first_bvh_cull_pong
            },
            view_offset,
            previous_view_offset,
            pipelines.first_bvh_cull,
            &[ping as u32, rightmost_slot],
        );
        pass.dispatch_workgroups_indirect(
            if ping {
                &resources.first_bvh_cull_dispatch_front
            } else {
                &resources.first_bvh_cull_dispatch_back
            },
            0,
        );

        // The queue that was just read from is written to by the BVH level after next, so its count
        // needs clearing first. Buffers can't be cleared inside of a pass, hence the pass per level.
        drop(pass);
        ctx.command_encoder().clear_buffer(
            if ping {
                &resources.first_bvh_cull_count_front
            } else {
                &resources.first_bvh_cull_count_back
            },
            0,
            Some(4),
        );
        ctx.command_encoder().clear_buffer(
            if ping {
                &resources.first_bvh_cull_dispatch_front
            } else {
                &resources.first_bvh_cull_dispatch_back
            },
            0,
            Some(4),
        );
        ping.toggle();
        pass = begin_compute_pass(ctx, "meshlet_first_cull");
    }

    set_cull_state(
        &mut pass,
        &bind_groups.first_meshlet_cull,
        view_offset,
        previous_view_offset,
        pipelines.first_meshlet_cull,
        &[rightmost_slot],
    );
    pass.dispatch_workgroups_indirect(&resources.front_meshlet_cull_dispatch, 0);
    remap_1d_to_2d(
        &mut pass,
        pipelines.remap_1d_to_2d_dispatch,
        bind_groups.remap_1d_to_2d_dispatch.as_ref(),
    );
    software_raster(&mut pass, bind_groups, resources, view_offset, pipelines);
    drop(pass);
    hardware_raster(
        ctx,
        true,
        bind_groups,
        resources,
        view_offset,
        pipelines,
        camera,
    );

    // Second pass: build a depth pyramid from what was just rasterized, and use it to re-test
    // everything that the first pass culled as occluded.
    let mut pass = begin_compute_pass(ctx, "meshlet_second_cull");
    fill_counts(&mut pass, bind_groups, pipelines);
    resources.depth_pyramid.downsample_depth_with_pass(
        &mut pass,
        &bind_groups.downsample_depth,
        pipelines.downsample_depth_first,
        pipelines.downsample_depth_second,
    );

    set_cull_state(
        &mut pass,
        &bind_groups.second_instance_cull,
        view_offset,
        previous_view_offset,
        pipelines.second_instance_cull,
        &[resources.scene_instance_count],
    );
    pass.dispatch_workgroups_indirect(&resources.second_pass_dispatch, 0);

    let mut ping = true;
    for _ in 0..resources.max_bvh_depth {
        set_cull_state(
            &mut pass,
            if ping {
                &bind_groups.second_bvh_cull_ping
            } else {
                &bind_groups.second_bvh_cull_pong
            },
            view_offset,
            previous_view_offset,
            pipelines.second_bvh_cull,
            &[ping as u32, rightmost_slot],
        );
        pass.dispatch_workgroups_indirect(
            if ping {
                &resources.second_bvh_cull_dispatch_front
            } else {
                &resources.second_bvh_cull_dispatch_back
            },
            0,
        );
        ping.toggle();
    }

    set_cull_state(
        &mut pass,
        &bind_groups.second_meshlet_cull,
        view_offset,
        previous_view_offset,
        pipelines.second_meshlet_cull,
        &[rightmost_slot],
    );
    pass.dispatch_workgroups_indirect(&resources.back_meshlet_cull_dispatch, 0);
    remap_1d_to_2d(
        &mut pass,
        pipelines.remap_1d_to_2d_dispatch,
        bind_groups.remap_1d_to_2d_dispatch.as_ref(),
    );
    software_raster(&mut pass, bind_groups, resources, view_offset, pipelines);
    drop(pass);
    hardware_raster(
        ctx,
        false,
        bind_groups,
        resources,
        view_offset,
        pipelines,
        camera,
    );

    // Build the depth pyramid that the next frame's first pass culls against.
    let mut pass = begin_compute_pass(ctx, "meshlet_downsample_depth");
    fill_counts(&mut pass, bind_groups, pipelines);
    resources.depth_pyramid.downsample_depth_with_pass(
        &mut pass,
        &bind_groups.downsample_depth,
        pipelines.downsample_depth_first,
        pipelines.downsample_depth_second,
    );
}

fn begin_compute_pass<'a>(ctx: &'a mut RenderContext, label: &'static str) -> ComputePass<'a> {
    ctx.command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        })
}

// TODO: Replace this with vkCmdClearColorImage once wgpu supports it
fn clear_visibility_buffer(
    pass: &mut ComputePass,
    clear_visibility_buffer_bind_group: &BindGroup,
    clear_visibility_buffer_pipeline: &ComputePipeline,
    view_size: UVec2,
) {
    pass.set_pipeline(clear_visibility_buffer_pipeline);
    pass.set_immediates(0, bytemuck::bytes_of(&view_size));
    pass.set_bind_group(0, clear_visibility_buffer_bind_group, &[]);
    pass.dispatch_workgroups(view_size.x.div_ceil(16), view_size.y.div_ceil(16), 1);
}

/// Sets the pipeline, bind group, and immediates for dispatching one of the culling pipelines.
fn set_cull_state(
    pass: &mut ComputePass,
    bind_group: &BindGroup,
    view_offset: &ViewUniformOffset,
    previous_view_offset: &PreviousViewUniformOffset,
    pipeline: &ComputePipeline,
    immediates: &[u32],
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(
        0,
        bind_group,
        &[view_offset.offset, previous_view_offset.offset],
    );
    pass.set_immediates(0, bytemuck::cast_slice(immediates));
}

fn remap_1d_to_2d(
    pass: &mut ComputePass,
    pipeline: Option<&ComputePipeline>,
    bind_group: Option<&BindGroup>,
) {
    if let (Some(pipeline), Some(bind_group)) = (pipeline, bind_group) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

fn software_raster(
    pass: &mut ComputePass,
    bind_groups: &MeshletViewBindGroups,
    resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    pipelines: &ViewPipelines,
) {
    pass.set_pipeline(pipelines.software_raster);
    pass.set_bind_group(
        0,
        &bind_groups.visibility_buffer_raster,
        &[view_offset.offset],
    );
    pass.dispatch_workgroups_indirect(
        &resources.visibility_buffer_software_raster_indirect_args,
        0,
    );
}

fn hardware_raster(
    ctx: &mut RenderContext,
    first_pass: bool,
    bind_groups: &MeshletViewBindGroups,
    resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    pipelines: &ViewPipelines,
    camera: Option<&ExtractedCamera>,
) {
    let mut hardware_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some(if first_pass {
            "raster_hardware_first"
        } else {
            "raster_hardware_second"
        }),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &resources.dummy_render_target.default_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(LinearRgba::BLACK.into()),
                store: StoreOp::Discard,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some(viewport) = camera.and_then(|camera| camera.viewport.as_ref()) {
        hardware_pass.set_camera_viewport(viewport);
    }
    hardware_pass.set_render_pipeline(pipelines.hardware_raster);
    hardware_pass.set_immediates(0, &resources.rightmost_slot.to_le_bytes());
    hardware_pass.set_bind_group(
        0,
        &bind_groups.visibility_buffer_raster,
        &[view_offset.offset],
    );
    hardware_pass.draw_indirect(
        &resources.visibility_buffer_hardware_raster_indirect_args,
        0,
    );
}

/// Accumulates the counts of clusters that were just rasterized, and resets them for the next
/// time the view is culled.
fn fill_counts(
    pass: &mut ComputePass,
    bind_groups: &MeshletViewBindGroups,
    pipelines: &ViewPipelines,
) {
    pass.set_pipeline(pipelines.fill_counts);
    pass.set_bind_group(0, &bind_groups.fill_counts, &[]);
    pass.dispatch_workgroups(1, 1, 1);
}

fn resolve_depth(
    ctx: &mut RenderContext,
    depth_stencil_attachment: RenderPassDepthStencilAttachment,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    resolve_depth_pipeline: &RenderPipeline,
    camera: &ExtractedCamera,
) {
    let mut resolve_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("resolve_depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(depth_stencil_attachment),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some(viewport) = &camera.viewport {
        resolve_pass.set_camera_viewport(viewport);
    }
    resolve_pass.set_render_pipeline(resolve_depth_pipeline);
    resolve_pass.set_bind_group(0, &meshlet_view_bind_groups.resolve_depth, &[]);
    resolve_pass.draw(0..3, 0..1);
}

fn resolve_material_depth(
    ctx: &mut RenderContext,
    meshlet_view_resources: &MeshletViewResources,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    resolve_material_depth_pipeline: &RenderPipeline,
    camera: &ExtractedCamera,
) {
    if let (Some(material_depth), Some(resolve_material_depth_bind_group)) = (
        meshlet_view_resources.material_depth.as_ref(),
        meshlet_view_bind_groups.resolve_material_depth.as_ref(),
    ) {
        let mut resolve_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("resolve_material_depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &material_depth.default_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(viewport) = &camera.viewport {
            resolve_pass.set_camera_viewport(viewport);
        }
        resolve_pass.set_render_pipeline(resolve_material_depth_pipeline);
        resolve_pass.set_bind_group(0, resolve_material_depth_bind_group, &[]);
        resolve_pass.draw(0..3, 0..1);
    }
}
