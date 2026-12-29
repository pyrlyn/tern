package ci

import (
	"github.com/pyrlyn/ci/pipeline"
	shared "github.com/pyrlyn/ci/steps"
)

// Order: `format` on Linux, then the macOS build and the Sonar scan. A failed job stops the rest.
// A pull request starts this once, when it is opened or marked ready for review; drafts and later
// pushes start nothing. Comment `/ci` or `run ci` on the pull request to run it for the last commit
// (ci-command.yml). GitHub does not count such a run on the pull request, so `manual-result` copies
// its result to the commit.
workflows: ci: {
	name: "CI"
	on: {
		push: branches:      ["main"]
		pull_request: types: pipeline.#PullRequestTypes
		workflow_dispatch: null
	}
	permissions: contents: "read"
	concurrency: pipeline.#Concurrency & {#push: "ref"}
	jobs: {
		workflows: pipeline.#Generated & {#stopRun: true}
		format: {
			name:              "Format"
			if:                pipeline.#NotDraft
			"runs-on":         "ubuntu-24.04"
			"timeout-minutes": 10
			steps: [{
				uses: shared.#Actions.checkout.ref
				with: "persist-credentials": false
			}, {
				name: "Install pinned Zig"
				uses: shared.#Actions.mise.ref
				with: version: "2026.12.15"
			}, {
				name: "Check formatting"
				run:  "zig fmt --check build.zig src"
			}]
		}
		build: {
			name:              "Build (macOS)"
			needs:             ["workflows", "format"]
			"runs-on":         "macos-26"
			"timeout-minutes": 10
			permissions: {
				contents: "read"
				actions:  "write" // stop the run when this job fails
			}
			steps: [{
				uses: shared.#Actions.checkout.ref
				with: "persist-credentials": false
			}, {
				name: "Install pinned Zig"
				uses: shared.#Actions.mise.ref
				with: version: "2026.12.15"
			}, {
				name: "Build release binary"
				run:  "zig build --release=fast --summary all"
			}, {
				name: "Run unit tests"
				run:  "zig build test --summary all"
			}, {
				// The engine compiles the kernels at start, which needs a model and a GPU. This catches
				// errors in the shader source without them.
				name: "Compile Metal kernels"
				run:  "xcrun -sdk macosx metal -c src/kernels.metal -o /dev/null"
			}, {
				if:   "failure()"
				uses: pipeline.#Uses.stopRun
			}]
		}
		sonar: {
			needs: ["workflows", "format"]
			permissions: {
				contents: "read"
				actions:  "write"
			}
			uses: "./.github/workflows/sonar.yml"
			secrets: SONAR_TOKEN: "${{ secrets.SONAR_TOKEN }}"
		}
		"manual-result": pipeline.#ManualResult & {needs: ["workflows", "format", "build", "sonar"]}
	}
}
