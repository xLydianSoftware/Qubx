//! Hands `memory` to numpy, as a handler of its C API (NEP 49).

use std::ffi::{c_char, c_void, CStr};

use numpy::PY_ARRAY_API;
use pyo3::exceptions::PyValueError;
use pyo3::ffi::{PyCapsule_GetPointer, PyCapsule_New};
use pyo3::prelude::*;

use crate::memory::{drop, size, take, BIG};

const CAPSULE: &CStr = c"mem_handler";

/// numpy's `PyDataMemAllocator`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Allocator {
    ctx: *mut c_void,
    malloc: unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void,
    calloc: unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut c_void,
    realloc: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void,
    free: unsafe extern "C" fn(*mut c_void, *mut c_void, usize),
}

/// numpy's `PyDataMem_Handler`.
#[repr(C)]
struct Handler {
    name: [c_char; 127],
    version: u8,
    allocator: Allocator,
}

// `ctx` is numpy's own allocator, which stays in use for what `memory` does not put into files

unsafe extern "C" fn malloc(ctx: *mut c_void, bytes: usize) -> *mut c_void {
    let usual = &*ctx.cast::<Allocator>();
    if bytes < BIG {
        return (usual.malloc)(usual.ctx, bytes);
    }
    take(bytes, || (usual.malloc)(usual.ctx, bytes).cast()).cast()
}

unsafe extern "C" fn calloc(ctx: *mut c_void, count: usize, each: usize) -> *mut c_void {
    let usual = &*ctx.cast::<Allocator>();
    match count.checked_mul(each) {
        Some(bytes) if bytes >= BIG => take(bytes, || (usual.calloc)(usual.ctx, count, each).cast()).cast(),
        _ => (usual.calloc)(usual.ctx, count, each),
    }
}

unsafe extern "C" fn realloc(ctx: *mut c_void, at: *mut c_void, bytes: usize) -> *mut c_void {
    let usual = &*ctx.cast::<Allocator>();
    let Some(old) = size(at.cast()) else { return (usual.realloc)(usual.ctx, at, bytes) };
    let new = malloc(ctx, bytes);
    if !new.is_null() {
        std::ptr::copy_nonoverlapping(at.cast::<u8>(), new.cast::<u8>(), old.min(bytes));
        free(ctx, at, old);
    }
    new
}

unsafe extern "C" fn free(ctx: *mut c_void, at: *mut c_void, bytes: usize) {
    let usual = &*ctx.cast::<Allocator>();
    if bytes < BIG || drop(at.cast()) {
        (usual.free)(usual.ctx, at, bytes);
    }
}

/// The handler. It lives as long as the process, as any array may still need it.
#[pyfunction]
pub fn numpy_memory(py: Python<'_>) -> PyResult<PyObject> {
    unsafe {
        let usual = Bound::from_owned_ptr_or_err(py, PY_ARRAY_API.PyDataMem_GetHandler(py))?;
        let handler = PyCapsule_GetPointer(usual.as_ptr(), CAPSULE.as_ptr()).cast::<Handler>();
        if handler.is_null() || (*handler).version != 1 {
            return Err(PyValueError::new_err("this numpy has another kind of memory handler"));
        }
        std::mem::forget(usual);
        let ctx = std::ptr::addr_of_mut!((*handler).allocator).cast();
        let mut name = [0; 127];
        name.iter_mut().zip(b"qx").for_each(|(to, &from)| *to = from as c_char);
        let handler = Handler { name, version: 1, allocator: Allocator { ctx, malloc, calloc, realloc, free } };
        let handler = Box::into_raw(Box::new(handler)).cast();
        Bound::from_owned_ptr_or_err(py, PyCapsule_New(handler, CAPSULE.as_ptr(), None)).map(Bound::unbind)
    }
}

/// Makes numpy use this handler in the current context, and returns the one before.
#[pyfunction]
pub fn use_memory(py: Python<'_>, handler: PyObject) -> PyResult<PyObject> {
    unsafe { Bound::from_owned_ptr_or_err(py, PY_ARRAY_API.PyDataMem_SetHandler(py, handler.as_ptr())) }
        .map(Bound::unbind)
}
