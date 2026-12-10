# Builds Machus against the MLX C++ library shipped in the `mlx` Python
# package (pip install mlx). Override MLX to point at another install:
#   make MLX=/path/to/site-packages/mlx
PYTHON ?= python3
MLX ?= $(shell $(PYTHON) -c "import mlx; print(list(mlx.__path__)[0])" 2>/dev/null)

ifeq ($(MLX),)
$(error MLX not found: pip install mlx, or run make MLX=/path/to/site-packages/mlx)
endif

export CGO_CPPFLAGS := -I$(MLX)/include
export CGO_LDFLAGS := -L$(MLX)/lib -Wl,-rpath,$(MLX)/lib

.PHONY: build test vet clean

build:
	go build -o bin/machus ./cmd/machus

test:
	go test ./...

vet:
	go vet ./...

clean:
	rm -rf bin
