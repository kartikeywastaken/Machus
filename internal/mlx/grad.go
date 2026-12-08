package mlx

/*
#include "bridge.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"runtime"
	"runtime/cgo"
	"unsafe"
)

// Func is a function MLX can differentiate: arrays in, arrays out.
//
// Inside it, use ordinary package ops. The arrays it receives, and any arrays
// it creates, are only valid during the call: they are freed when it returns.
// Arrays captured from outside (e.g. frozen model weights) are untouched.
type Func func(xs []*Array) []*Array

// ValueAndGrad returns a function that runs f and also computes the gradient
// of f's first output, which must be a scalar (the loss), with respect to
// the inputs at argnums (default: input 0).
//
// "Gradient" = for each number in the input, how much the loss changes if
// that number is nudged up a little. Training moves the inputs a small step
// against the gradient so the loss goes down.
func ValueAndGrad(f Func, argnums ...int) func(xs []*Array) (values, grads []*Array) {
	if len(argnums) == 0 {
		argnums = []int{0}
	}
	return func(xs []*Array) ([]*Array, []*Array) {
		if len(xs) == 0 {
			fail("ValueAndGrad: no inputs")
		}
		for _, n := range argnums {
			if n < 0 || n >= len(xs) {
				fail("ValueAndGrad: argnum %d out of range for %d inputs", n, len(xs))
			}
		}
		// A cgo.Handle lets C++ refer to the Go function by number, since C
		// may not hold Go pointers.
		h := cgo.NewHandle(f)
		defer h.Delete()

		in := handles(xs)
		an, ann := cInts(argnums, true)
		var vals, grads C.mlx_vector
		var err *C.char
		C.mlx_value_and_grad(C.uintptr_t(h), &in[0], C.int(len(in)), an, ann, &vals, &grads, &err)
		runtime.KeepAlive(xs)
		check(err)
		return fromVector(vals), fromVector(grads)
	}
}

// machusCallGoFunc is called by the C++ bridge whenever MLX needs to run a Go
// Func (once per ValueAndGrad call, and possibly again during recomputation).
//
// Two rules make this safe:
//   - A Go panic must never unwind into C++ frames, so every panic is
//     recovered here and returned as an error string; C++ turns it back
//     into an exception, and the outer call turns that into a Go panic.
//   - Everything created during the call is freed when it returns; the
//     outputs survive because C++ has already copied them.
//
//export machusCallGoFunc
func machusCallGoFunc(fn C.uintptr_t, inputs *C.mlx_array, n C.int, out C.mlx_vector, cerr **C.char) (rc C.int) {
	defer func() {
		if r := recover(); r != nil {
			msg := fmt.Sprint(r)
			if e, ok := r.(*Error); ok {
				msg = e.Msg
			} else {
				msg = "panic in Go function: " + msg
			}
			*cerr = C.CString(msg) // malloc'd; the bridge frees it
			rc = 1
		}
	}()

	f := cgo.Handle(fn).Value().(Func)
	ins := unsafe.Slice(inputs, int(n))

	Scoped(func() []*Array {
		xs := make([]*Array, len(ins))
		for i, p := range ins {
			xs[i] = wrap(p)
		}
		for _, o := range f(xs) {
			C.mlx_vector_push(out, o.handle())
			runtime.KeepAlive(o)
		}
		return nil
	})
	return 0
}

// fromVector takes ownership of a bridge array list and frees the list.
func fromVector(v C.mlx_vector) []*Array {
	defer C.mlx_vector_free(v)
	n := int(C.mlx_vector_size(v))
	out := make([]*Array, n)
	for i := range out {
		out[i] = wrap(C.mlx_vector_get(v, C.int(i)))
	}
	return out
}
