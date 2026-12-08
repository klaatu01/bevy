use bevy_render::{
    render_resource::{
        encase::{
            internal::WriteInto, ShaderSize, ShaderType, StorageBuffer as StorageBufferWrapper,
        },
        BindingResource, Buffer, BufferBinding, BufferInitDescriptor, BufferSize, BufferUsages,
    },
    renderer::{RenderDevice, RenderQueue},
};
use core::mem;

/// A GPU storage buffer holding one element per instance.
///
/// The elements are rebuilt on the CPU every frame, but only the ones that differ from what the
/// GPU buffer already holds are uploaded. Most instances don't change from one frame to the next,
/// and comparing them is far cheaper than uploading them.
pub struct InstanceBuffer<T> {
    label: &'static str,
    /// The elements for the current frame.
    values: Vec<T>,
    /// The elements that the GPU buffer currently holds, starting from its first byte.
    uploaded: Vec<T>,
    buffer: Option<Buffer>,
    /// The size in bytes of the elements that were last written.
    written_size: Option<BufferSize>,
    scratch: StorageBufferWrapper<Vec<u8>>,
}

impl<T: ShaderType + ShaderSize + WriteInto + PartialEq> InstanceBuffer<T> {
    pub fn new(label: &'static str) -> Self {
        Self {
            label,
            values: Vec::new(),
            uploaded: Vec::new(),
            buffer: None,
            written_size: None,
            scratch: StorageBufferWrapper::new(Vec::new()),
        }
    }

    /// The elements for the current frame. [`Self::write_buffer`] leaves this empty.
    pub fn get_mut(&mut self) -> &mut Vec<T> {
        &mut self.values
    }

    pub fn binding(&self) -> Option<BindingResource<'_>> {
        Some(BindingResource::Buffer(BufferBinding {
            buffer: self.buffer.as_ref()?,
            offset: 0,
            size: self.written_size,
        }))
    }

    /// Uploads the current frame's elements to the GPU buffer, skipping any at the start and end
    /// that the buffer already holds, and then clears them ready for the next frame.
    pub fn write_buffer(&mut self, render_device: &RenderDevice, render_queue: &RenderQueue) {
        if self.values.is_empty() {
            return;
        }

        let element_size = u64::from(T::min_size());
        let size = self.values.len() as u64 * element_size;
        debug_assert_eq!(self.values.size().get(), size);

        match &self.buffer {
            Some(buffer) if buffer.size() >= size => {
                // Find the first and last elements that changed. Any new elements past the end of
                // what was uploaded before always need uploading.
                let common = self.values.len().min(self.uploaded.len());
                let changed = |(new, old): (&T, &T)| new != old;
                let start = self.values[..common]
                    .iter()
                    .zip(&self.uploaded[..common])
                    .position(changed)
                    .unwrap_or(common);
                let end = if self.values.len() > common {
                    self.values.len()
                } else {
                    self.values[start..common]
                        .iter()
                        .zip(&self.uploaded[start..common])
                        .rposition(changed)
                        .map_or(start, |last| start + last + 1)
                };

                if start < end {
                    self.scratch.write(&self.values[start..end]).unwrap();
                    render_queue.write_buffer(
                        buffer,
                        start as u64 * element_size,
                        &self.scratch.as_ref()[..(end - start) * element_size as usize],
                    );
                }
            }
            // There's no buffer yet, or it's too small
            _ => {
                self.scratch.write(&self.values).unwrap();
                self.buffer = Some(
                    render_device.create_buffer_with_data(&BufferInitDescriptor {
                        label: Some(self.label),
                        contents: &self.scratch.as_ref()[..size as usize],
                        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                    }),
                );
            }
        }
        self.written_size = BufferSize::new(size);

        // The buffer now holds exactly this frame's elements
        mem::swap(&mut self.values, &mut self.uploaded);
        self.values.clear();
    }
}
