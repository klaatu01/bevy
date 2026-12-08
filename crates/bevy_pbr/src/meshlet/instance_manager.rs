use super::{
    instance_buffer::InstanceBuffer, meshlet_mesh_manager::MeshletMeshManager, MeshletMesh,
    MeshletMesh3d,
};
use crate::{
    meshlet::asset::MeshletAabb, MeshFlags, MeshTransforms, MeshUniform, PreviousGlobalTransform,
    RenderMaterialInstances,
};
use bevy_asset::{AssetEvent, AssetServer, Assets, UntypedAssetId};
use bevy_camera::visibility::RenderLayers;
use bevy_ecs::{
    entity::{Entities, Entity, EntityHashMap},
    message::MessageReader,
    query::Has,
    resource::Resource,
    system::{Local, Query, Res, ResMut, SystemState},
};
use bevy_light::{NotShadowCaster, NotShadowReceiver};
use bevy_platform::collections::HashMap;
use bevy_render::{
    material_bind_groups::{MaterialBindingId, RenderMaterialBindings},
    render_resource::StorageBuffer,
    sync_world::MainEntity,
    MainWorld,
};
use bevy_transform::components::GlobalTransform;
use core::ops::DerefMut;

/// Manages data for each entity with a [`MeshletMesh`].
#[derive(Resource)]
pub struct InstanceManager {
    /// Amount of instances in the scene.
    pub scene_instance_count: u32,
    /// The max BVH depth of any instance in the scene. This is used to control the number of
    /// dependent dispatches emitted for BVH traversal.
    pub max_bvh_depth: u32,

    /// Per-instance [`MainEntity`], [`RenderLayers`], and [`NotShadowCaster`].
    pub instances: Vec<(MainEntity, RenderLayers, bool)>,
    /// Per-instance [`MeshUniform`].
    pub instance_uniforms: InstanceBuffer<MeshUniform>,
    /// Per-instance model-space AABB.
    pub instance_aabbs: InstanceBuffer<MeshletAabb>,
    /// Per-instance material ID.
    pub instance_material_ids: InstanceBuffer<u32>,
    /// Per-instance index to the root node of the instance's BVH.
    pub instance_bvh_root_nodes: InstanceBuffer<u32>,
    /// Per-view per-instance visibility bit. Used for [`RenderLayers`] and [`NotShadowCaster`] support.
    pub view_instance_visibility: EntityHashMap<StorageBuffer<Vec<u32>>>,
    /// Whether any instance has a [`RenderLayers`] component.
    pub any_instance_has_render_layers: bool,
    /// Whether any instance has a [`NotShadowCaster`] component.
    pub any_instance_is_not_shadow_caster: bool,

    /// The materials used by at least one instance, without duplicates.
    /// Filled by [`Self::collect_materials`].
    materials: Vec<UntypedAssetId>,
    /// Map of material asset to its index in [`Self::materials`].
    material_index_lookup: HashMap<UntypedAssetId, u32>,
    /// Per-instance index into [`Self::materials`], or `u32::MAX` if the instance has no material.
    instance_material_indices: Vec<u32>,
    /// Whether [`Self::collect_materials`] has ran this frame.
    materials_collected: bool,
    /// Material ID of each material in [`Self::materials`], or 0 if it has not been assigned one.
    material_ids: Vec<u32>,
    /// Next material ID available.
    next_material_id: u32,
}

impl InstanceManager {
    pub fn new() -> Self {
        Self {
            scene_instance_count: 0,
            max_bvh_depth: 0,

            instances: Vec::new(),
            instance_uniforms: InstanceBuffer::new("meshlet_instance_uniforms"),
            instance_aabbs: InstanceBuffer::new("meshlet_instance_aabbs"),
            instance_material_ids: InstanceBuffer::new("meshlet_instance_material_ids"),
            instance_bvh_root_nodes: InstanceBuffer::new("meshlet_instance_bvh_root_nodes"),
            view_instance_visibility: EntityHashMap::default(),
            any_instance_has_render_layers: false,
            any_instance_is_not_shadow_caster: false,

            materials: Vec::new(),
            material_index_lookup: HashMap::default(),
            instance_material_indices: Vec::new(),
            materials_collected: false,
            material_ids: Vec::new(),
            next_material_id: 0,
        }
    }

    pub fn add_instance(
        &mut self,
        instance: MainEntity,
        root_bvh_node: u32,
        aabb: MeshletAabb,
        bvh_depth: u32,
        transform: &GlobalTransform,
        previous_transform: Option<&PreviousGlobalTransform>,
        render_layers: Option<&RenderLayers>,
        mesh_material_ids: &RenderMaterialInstances,
        render_material_bindings: &RenderMaterialBindings,
        not_shadow_receiver: bool,
        not_shadow_caster: bool,
    ) {
        // Build a MeshUniform for the instance
        let transform = transform.affine();
        let previous_transform = previous_transform.map(|t| t.0).unwrap_or(transform);
        let mut flags = if not_shadow_receiver {
            MeshFlags::empty()
        } else {
            MeshFlags::SHADOW_RECEIVER
        };
        if transform.matrix3.determinant().is_sign_positive() {
            flags |= MeshFlags::SIGN_DETERMINANT_MODEL_3X3;
        }
        let transforms = MeshTransforms {
            world_from_local: transform.into(),
            previous_world_from_local: previous_transform.into(),
            flags: flags.bits(),
        };

        let mesh_material = mesh_material_ids.mesh_material(instance);
        let mesh_material_binding_id = if let Some(mesh_material) = mesh_material {
            render_material_bindings
                .get(&mesh_material)
                .cloned()
                .unwrap_or_default()
        } else {
            // Use a dummy binding ID if the mesh has no material
            MaterialBindingId::default()
        };

        let mesh_uniform = MeshUniform::new(
            &transforms,
            0,
            mesh_material_binding_id.slot,
            None,
            None,
            None,
            None,
            None,
        );

        // Append instance data
        self.instances.push((
            instance,
            render_layers.cloned().unwrap_or(RenderLayers::default()),
            not_shadow_caster,
        ));
        self.instance_uniforms.get_mut().push(mesh_uniform);
        self.instance_aabbs.get_mut().push(aabb);
        self.instance_material_ids.get_mut().push(0);
        self.instance_bvh_root_nodes.get_mut().push(root_bvh_node);

        self.scene_instance_count += 1;
        self.max_bvh_depth = self.max_bvh_depth.max(bvh_depth);
        self.any_instance_has_render_layers |= render_layers.is_some();
        self.any_instance_is_not_shadow_caster |= not_shadow_caster;
    }

    /// Finds the material of every instance, if that has not already been done this frame.
    ///
    /// Must be called before using [`Self::materials`] or [`Self::get_material_id`].
    pub fn collect_materials(&mut self, render_material_instances: &RenderMaterialInstances) {
        if self.materials_collected {
            return;
        }
        self.materials_collected = true;

        // Instances are often spawned in runs that share a material,
        // so remember the last one to skip most of the map lookups.
        let mut previous = None;
        for (instance, _, _) in &self.instances {
            let Some(material) = render_material_instances.mesh_material(*instance) else {
                self.instance_material_indices.push(u32::MAX);
                continue;
            };

            let material_index = match previous {
                Some((previous_material, material_index)) if previous_material == material => {
                    material_index
                }
                _ => *self
                    .material_index_lookup
                    .entry(material)
                    .or_insert_with(|| {
                        self.materials.push(material);
                        self.materials.len() as u32 - 1
                    }),
            };
            previous = Some((material, material_index));
            self.instance_material_indices.push(material_index);
        }
        self.material_ids.resize(self.materials.len(), 0);
    }

    /// The materials used by at least one instance, without duplicates.
    pub fn materials(&self) -> &[UntypedAssetId] {
        &self.materials
    }

    /// Get the material ID for a [`crate::Material`], given its index in [`Self::materials`].
    pub fn get_material_id(&mut self, material_index: usize) -> u32 {
        let material_id = &mut self.material_ids[material_index];
        if *material_id == 0 {
            self.next_material_id += 1;
            *material_id = self.next_material_id;
        }
        *material_id
    }

    pub fn reset(&mut self, entities: &Entities) {
        self.scene_instance_count = 0;
        self.max_bvh_depth = 0;

        self.instances.clear();
        self.instance_uniforms.get_mut().clear();
        self.instance_aabbs.get_mut().clear();
        self.instance_material_ids.get_mut().clear();
        self.instance_bvh_root_nodes.get_mut().clear();
        self.view_instance_visibility
            .retain(|view_entity, _| entities.contains(*view_entity));
        self.view_instance_visibility
            .values_mut()
            .for_each(|b| b.get_mut().clear());

        self.any_instance_has_render_layers = false;
        self.any_instance_is_not_shadow_caster = false;

        self.materials.clear();
        self.material_index_lookup.clear();
        self.instance_material_indices.clear();
        self.materials_collected = false;
        self.material_ids.clear();
        self.next_material_id = 0;
    }
}

pub fn extract_meshlet_mesh_entities(
    mut meshlet_mesh_manager: ResMut<MeshletMeshManager>,
    mut instance_manager: ResMut<InstanceManager>,
    // TODO: Replace main_world and system_state when Extract<ResMut<Assets<MeshletMesh>>> is possible
    mut main_world: ResMut<MainWorld>,
    mesh_material_ids: Res<RenderMaterialInstances>,
    render_material_bindings: Res<RenderMaterialBindings>,
    mut system_state: Local<
        Option<
            SystemState<(
                Query<(
                    Entity,
                    &MeshletMesh3d,
                    &GlobalTransform,
                    Option<&PreviousGlobalTransform>,
                    Option<&RenderLayers>,
                    Has<NotShadowReceiver>,
                    Has<NotShadowCaster>,
                )>,
                Res<AssetServer>,
                ResMut<Assets<MeshletMesh>>,
                MessageReader<AssetEvent<MeshletMesh>>,
            )>,
        >,
    >,
    render_entities: &Entities,
) {
    // Get instances query
    if system_state.is_none() {
        *system_state = Some(SystemState::new(&mut main_world));
    }
    let system_state = system_state.as_mut().unwrap();
    let (instances_query, asset_server, mut assets, mut asset_events) =
        system_state.get_mut(&mut main_world).unwrap();

    // Reset per-frame data
    instance_manager.reset(render_entities);

    // Free GPU buffer space for any modified or dropped MeshletMesh assets
    for asset_event in asset_events.read() {
        if let AssetEvent::Unused { id } | AssetEvent::Modified { id } = asset_event {
            meshlet_mesh_manager.remove(id);
        }
    }

    // Iterate over every instance
    // TODO: Switch to change events to not upload every instance every frame.
    for (
        instance,
        meshlet_mesh,
        transform,
        previous_transform,
        render_layers,
        not_shadow_receiver,
        not_shadow_caster,
    ) in &instances_query
    {
        let (root_bvh_node, aabb, bvh_depth) = match meshlet_mesh_manager.get(meshlet_mesh.id()) {
            // The instance's MeshletMesh asset data has already been uploaded
            Some(uploaded) => uploaded,
            None => {
                // Skip instances with an unloaded MeshletMesh asset. Asking the asset server is
                // semi-expensive, so it's only done for assets that haven't been uploaded yet.
                if asset_server.is_managed(meshlet_mesh.id())
                    && !asset_server.is_loaded_with_dependencies(meshlet_mesh.id())
                {
                    continue;
                }

                // Upload the instance's MeshletMesh asset data
                meshlet_mesh_manager.queue_upload_if_needed(meshlet_mesh.id(), &mut assets)
            }
        };

        // Add the instance's data to the instance manager
        instance_manager.add_instance(
            instance.into(),
            root_bvh_node,
            aabb,
            bvh_depth,
            transform,
            previous_transform,
            render_layers,
            &mesh_material_ids,
            &render_material_bindings,
            not_shadow_receiver,
            not_shadow_caster,
        );
    }
}

/// For each entity in the scene, record what material ID its material was assigned in the `prepare_material_meshlet_meshes` systems.
pub fn queue_material_meshlet_meshes(
    mut instance_manager: ResMut<InstanceManager>,
    render_material_instances: Res<RenderMaterialInstances>,
) {
    let instance_manager = instance_manager.deref_mut();
    instance_manager.collect_materials(&render_material_instances);

    let instance_material_ids = instance_manager.instance_material_ids.get_mut();
    for (instance_material_id, material_index) in instance_material_ids
        .iter_mut()
        .zip(&instance_manager.instance_material_indices)
    {
        // Materials that were not assigned an ID, and instances with no material, are left as 0
        if let Some(material_id) = instance_manager.material_ids.get(*material_index as usize) {
            *instance_material_id = *material_id;
        }
    }
}
