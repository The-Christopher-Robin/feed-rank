PROTO_DIR := proto
GO_OUT    := serving/gen/feedrankpb
PY_DIRS   := pipelines training safeguards

.PHONY: proto build test clean up down py-install bench

proto:
	@mkdir -p $(GO_OUT)
	protoc --proto_path=$(PROTO_DIR) \
		--go_out=$(GO_OUT) --go_opt=paths=source_relative \
		--go-grpc_out=$(GO_OUT) --go-grpc_opt=paths=source_relative \
		$(PROTO_DIR)/feedrank.proto

build:
	cd serving && go build -o ../bin/feedrank-serve ./...
	cd serving && go build -o ../bin/feedrank-loadgen ./cmd/loadgen

test:
	cd serving && go test ./...
	cd pipelines && python -m pytest -q
	cd training && python -m pytest -q
	cd safeguards && python -m pytest -q

py-install:
	pip install -r pipelines/requirements.txt
	pip install -r training/requirements.txt
	pip install -r safeguards/requirements.txt

up:
	docker compose up -d

down:
	docker compose down -v

bench:
	./bin/feedrank-loadgen -addr=localhost:50051 -qps=5000 -duration=30s -workers=128

clean:
	rm -rf bin/ $(GO_OUT)/ data/checkpoints/ data/events/ data/profiles/
