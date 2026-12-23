//! Memory for big arrays, of numpy and of the engine. Together they take at most a share of what there is; the others
//! are files without a name, which the kernel can write out and drop when memory runs short.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::ptr::null_mut;
use std::sync::{LazyLock, Mutex, MutexGuard};

use memmap2::MmapMut;

/// Bytes. Smaller ones are never files.
pub const BIG: usize = 16 << 20;
/// The part of the memory that big arrays may take when nothing else is said.
const SHARE: usize = 2;
/// Whether freed memory stays with the process, for the next array, until `give_back`.
const KEEPS: bool = cfg!(all(target_os = "linux", target_env = "gnu"));

#[derive(Default)]
struct Big {
    /// None: no files.
    folder: Option<PathBuf>,
    files: HashMap<usize, MmapMut>,
    /// Those in memory, with their sizes.
    held: HashMap<usize, usize>,
    total: usize,
    /// What the process has for them, free or not.
    kept: usize,
    /// What all take, files included, and the most of it since somebody asked.
    now: usize,
    most: usize,
    /// The most they may take, when that is said.
    limit: Option<usize>,
}

static ARRAYS: LazyLock<Mutex<Big>> = LazyLock::new(Mutex::default);

impl Big {
    /// `left`: what the process can still take.
    fn room(&self, left: impl FnOnce() -> usize) -> usize {
        self.limit.unwrap_or_else(|| (left() + self.kept) / SHARE).saturating_sub(self.total)
    }

    fn hold(&mut self, at: usize, size: usize) {
        self.held.insert(at, size);
        self.total += size;
        self.kept = self.kept.max(self.total);
        self.add(size);
    }

    fn release(&mut self, at: usize) {
        let Some(size) = self.held.remove(&at) else { return };
        self.total -= size;
        self.now -= size;
        if !KEEPS {
            self.kept = self.total;
        }
    }

    fn add(&mut self, size: usize) {
        self.now += size;
        self.most = self.most.max(self.now);
    }
}

fn arrays() -> MutexGuard<'static, Big> {
    ARRAYS.lock().unwrap_or_else(|broken| broken.into_inner())
}

/// Also has the process keep what is freed: glibc hands large arrays back to the kernel at once, and the next run pays
/// for empty pages again.
pub fn use_files(folder: PathBuf, limit: Option<usize>) {
    let mut big = arrays();
    (big.folder, big.limit) = (Some(folder), limit);
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::mallopt(libc::M_MMAP_MAX, 0);
        libc::mallopt(libc::M_TRIM_THRESHOLD, -1);
    }
}

/// Hands what is free back to the kernel.
pub fn give_back() {
    let mut big = arrays();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
    big.kept = big.total;
}

/// How many big arrays are files, and how many bytes all of them take.
pub fn state() -> (usize, usize) {
    let big = arrays();
    (big.files.len(), big.now)
}

/// The most bytes that big arrays took since the last call.
pub fn most() -> usize {
    let mut big = arrays();
    let now = big.now;
    std::mem::replace(&mut big.most, now)
}

/// Bytes that big arrays can still take before the next one is a file.
pub fn room() -> usize {
    arrays().room(left)
}

/// Zeroed room for a big array, from `usual` as long as the share lasts. Null when the disk is full.
pub fn take(size: usize, usual: impl FnOnce() -> *mut u8) -> *mut u8 {
    let mut big = arrays();
    if let Some(folder) = big.folder.as_ref().filter(|_| size > big.room(left)) {
        let Ok(mut map) = file(folder, size) else { return null_mut() };
        let at = map.as_mut_ptr();
        big.files.insert(at as usize, map);
        big.add(size);
        return at;
    }
    let at = usual();
    if !at.is_null() {
        big.hold(at as usize, size);
    }
    at
}

/// The size of a big array.
pub fn size(at: *mut u8) -> Option<usize> {
    let big = arrays();
    big.files.get(&(at as usize)).map(|map| map.len()).or_else(|| big.held.get(&(at as usize)).copied())
}

/// Lets go of an array; true when `usual` memory has to free it.
pub fn drop(at: *mut u8) -> bool {
    let mut big = arrays();
    big.release(at as usize);
    let file = big.files.remove(&(at as usize));
    big.now -= file.as_ref().map_or(0, |map| map.len());
    file.is_none()
}

fn file(folder: &PathBuf, size: usize) -> std::io::Result<MmapMut> {
    std::fs::create_dir_all(folder)?;
    let file = tempfile::tempfile_in(folder)?;
    reserve(&file, size)?;
    unsafe { MmapMut::map_mut(&file) }
}

/// Without this a full disk would kill the process at some later write.
#[cfg(target_os = "linux")]
fn reserve(file: &File, size: usize) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    match unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, size as libc::off_t) } {
        0 => Ok(()),
        error => Err(std::io::Error::from_raw_os_error(error)),
    }
}

#[cfg(not(target_os = "linux"))]
fn reserve(file: &File, size: usize) -> std::io::Result<()> {
    file.set_len(size as u64)
}

/// Bytes the process can still take: of the machine, and of every group it is in that has a limit.
#[cfg(target_os = "linux")]
fn left() -> usize {
    let read = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
    let number = |text: &str, name: &str| -> Option<usize> {
        text.lines().find_map(|line| line.strip_prefix(name)?.split_whitespace().next()?.parse().ok())
    };
    let mut left = number(&read("/proc/meminfo"), "MemAvailable:").map_or(usize::MAX, |kb| kb * 1024);
    let groups = read("/proc/self/cgroup");
    let mut group = groups.lines().find_map(|line| line.strip_prefix("0::")).unwrap_or_default();
    while let Some((parent, _)) = group.rsplit_once('/') {
        let folder = format!("/sys/fs/cgroup{group}");
        if let Ok(limit) = read(&format!("{folder}/memory.max")).trim().parse::<usize>() {
            let anonymous = number(&read(&format!("{folder}/memory.stat")), "anon ").unwrap_or(0);
            left = left.min(limit.saturating_sub(anonymous));
        }
        group = parent;
    }
    left
}

/// Not known elsewhere: a small machine.
#[cfg(not(target_os = "linux"))]
fn left() -> usize {
    16 << 30
}

/// The engine's own arrays, such as its fills.
pub struct Memory;

unsafe impl GlobalAlloc for Memory {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() < BIG {
            return System.alloc(layout);
        }
        take(layout.size(), || System.alloc(layout))
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        if layout.size() < BIG || drop(at) {
            System.dealloc(at, layout);
        }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if layout.size().max(size) < BIG {
            return System.realloc(at, layout, size);
        }
        let new = self.alloc(Layout::from_size_align_unchecked(size, layout.align()));
        if !new.is_null() {
            std::ptr::copy_nonoverlapping(at, new, size.min(layout.size()));
            self.dealloc(at, layout);
        }
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_freed_and_kept_is_room_for_the_next() {
        let mut big = Big::default();
        big.hold(1, 40);
        // 100 to begin with: half of it for arrays, of which 40 are taken
        assert_eq!(big.room(|| 60), 10);
        big.release(1);
        assert_eq!(big.room(|| if KEEPS { 60 } else { 100 }), 50);
    }
}
