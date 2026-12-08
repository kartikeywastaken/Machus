// Package modelio reads HuggingFace-style model folders: config.json, sharded
// .safetensors weight files, and the index that maps tensor names to shards.
//
// It only parses headers and metadata (pure Go, no MLX), so inspecting even a
// very large model is instant and uses almost no memory. Loading tensor data
// is the job of the numerical backend.
package modelio

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
)

// TensorInfo describes one tensor inside a .safetensors file, without its data.
type TensorInfo struct {
	Name  string
	DType string // as written in the file: "BF16", "F32", "U32", ...
	Shape []int
	File  string // shard file name (relative to the model folder)
	// Byte range of the data, relative to the start of the data section.
	Begin, End int64
}

// NumElements is the product of the shape.
func (t TensorInfo) NumElements() int64 {
	n := int64(1)
	for _, d := range t.Shape {
		n *= int64(d)
	}
	return n
}

// Bytes is the on-disk size of the tensor data.
func (t TensorInfo) Bytes() int64 { return t.End - t.Begin }

// SafetensorsHeader is the parsed header of one .safetensors file.
type SafetensorsHeader struct {
	Tensors  []TensorInfo      // sorted by name
	Metadata map[string]string // the optional "__metadata__" entry
	// DataStart is the file offset where tensor data begins (8 + header length).
	DataStart int64
}

// maxHeaderBytes guards against reading a corrupt or hostile length prefix.
const maxHeaderBytes = 100 << 20

// ReadSafetensorsHeader parses a .safetensors header.
//
// File layout: 8-byte little-endian header length N, then N bytes of JSON
// mapping tensor names to {dtype, shape, data_offsets}, then the raw data.
func ReadSafetensorsHeader(path string) (*SafetensorsHeader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var n uint64
	if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
		return nil, fmt.Errorf("%s: reading header length: %w", path, err)
	}
	if n == 0 || n > maxHeaderBytes {
		return nil, fmt.Errorf("%s: implausible header length %d", path, n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(f, buf); err != nil {
		return nil, fmt.Errorf("%s: reading header: %w", path, err)
	}

	var raw map[string]json.RawMessage
	if err := json.Unmarshal(buf, &raw); err != nil {
		return nil, fmt.Errorf("%s: header is not valid JSON: %w", path, err)
	}

	h := &SafetensorsHeader{DataStart: int64(8 + n), Metadata: map[string]string{}}
	for name, msg := range raw {
		if name == "__metadata__" {
			if err := json.Unmarshal(msg, &h.Metadata); err != nil {
				return nil, fmt.Errorf("%s: bad __metadata__: %w", path, err)
			}
			continue
		}
		var e struct {
			DType       string  `json:"dtype"`
			Shape       []int   `json:"shape"`
			DataOffsets []int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(msg, &e); err != nil {
			return nil, fmt.Errorf("%s: tensor %q: %w", path, name, err)
		}
		if len(e.DataOffsets) != 2 || e.DataOffsets[1] < e.DataOffsets[0] {
			return nil, fmt.Errorf("%s: tensor %q: bad data_offsets %v", path, name, e.DataOffsets)
		}
		h.Tensors = append(h.Tensors, TensorInfo{
			Name: name, DType: e.DType, Shape: e.Shape,
			Begin: e.DataOffsets[0], End: e.DataOffsets[1],
		})
	}
	sort.Slice(h.Tensors, func(i, j int) bool { return h.Tensors[i].Name < h.Tensors[j].Name })
	return h, nil
}
