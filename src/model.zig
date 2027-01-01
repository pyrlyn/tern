//! Model shape and the flat weight file produced by tools/convert.py.

const std = @import("std");

/// Shape of Ternary Bonsai 27B (Qwen3.5 27B hybrid attention): 2-bit ternary weights, one scale
/// per 128 weights.
pub const cfg = struct {
    pub const hidden = 5120;
    pub const inter = 17408;
    pub const layers = 64;
    pub const vocab = 248320;
    pub const bits = 2;
    pub const group = 128;
    pub const eps: f32 = 1e-6;

    /// Every `full_interval`-th layer uses softmax attention, the rest are gated delta nets.
    pub const full_interval = 4;
    pub const n_full = layers / full_interval;
    pub const n_linear = layers - n_full;

    pub const heads = 24;
    pub const kv_heads = 4;
    pub const head_dim = 256;
    pub const rot_dims = 64;
    pub const rope_base: f32 = 1e7;

    pub const lin_k_heads = 16;
    pub const lin_v_heads = 48;
    pub const lin_dk = 128;
    pub const lin_dv = 128;
    pub const conv_dim = 2 * lin_k_heads * lin_dk + lin_v_heads * lin_dv;
    pub const conv_taps = 4;

    pub fn isLinear(layer: usize) bool {
        return (layer + 1) % full_interval != 0;
    }
};

/// Shape of Qwen3.5-0.8B in MLX 4-bit, the draft model: 4-bit affine weights with a scale and a
/// bias per 64 weights, the same architecture and tokenizer as the main model.
pub const cfg_draft = struct {
    pub const hidden = 1024;
    pub const inter = 3584;
    pub const layers = 24;
    pub const vocab = 248320;
    pub const bits = 4;
    pub const group = 64;
    pub const eps: f32 = 1e-6;

    pub const full_interval = 4;
    pub const n_full = layers / full_interval;
    pub const n_linear = layers - n_full;

    pub const heads = 8;
    pub const kv_heads = 2;
    pub const head_dim = 256;
    pub const rot_dims = 64;
    pub const rope_base: f32 = 1e7;

    pub const lin_k_heads = 16;
    pub const lin_v_heads = 16;
    pub const lin_dk = 128;
    pub const lin_dv = 128;
    pub const conv_dim = 2 * lin_k_heads * lin_dk + lin_v_heads * lin_dv;
    pub const conv_taps = 4;

    pub fn isLinear(layer: usize) bool {
        return (layer + 1) % full_interval != 0;
    }
};

/// Every tensor and every expert slab starts on a multiple of this.
pub const page_size = 16384;

/// Alignment of a mapping: 16 KiB on Apple Silicon, where the engine hands it to Metal.
const map_align = std.heap.page_size_min;

/// How the bytes of a tensor are stored. Version 1 files only use the first three; the block
/// formats keep the layout of GGUF byte for byte.
pub const Dtype = enum(u32) {
    u32 = 0,
    f16 = 1,
    f32 = 2,
    /// MLX 4-bit affine words; scales and biases are separate tensors.
    affine4_g32 = 3,
    affine4_g64 = 4,
    q8_0 = 5,
    q4_k = 6,
    q6_k = 7,
    iq2_xxs = 8,
    q2_0_g64 = 9,
};

const Entry1 = extern struct {
    name: [48]u8,
    offset: u64,
    nbytes: u64,
    rows: u32,
    cols: u32,
    dtype: u32,
    _pad: u32,
};

/// Version 2 puts the expert count where version 1 has padding and adds the stride. For an expert
/// tensor, `offset`, `nbytes`, `rows` and `cols` describe expert 0.
const Entry2 = extern struct {
    name: [48]u8,
    offset: u64,
    nbytes: u64,
    rows: u32,
    cols: u32,
    dtype: u32,
    experts: u32,
    stride: u64,
};

/// The model description of a version 2 file. Unknown fields are ignored, so a newer converter
/// can add some.
pub const Shape = struct {
    architecture: []const u8,
    hidden: u32,
    inter: u32,
    vocab: u32,
    layers: []const Layer,
    moe: ?Moe = null,
    loop: ?Loop = null,
    /// Tokens a `sliding_attention` layer looks back.
    sliding_window: ?u32 = null,
    attn_softcap: ?f32 = null,
    final_softcap: ?f32 = null,
    eos_tokens: []const u32 = &.{},

    pub const Kind = enum { linear_attention, full_attention, sliding_attention };
    pub const Layer = struct { kind: Kind, moe: bool = false };
    pub const Moe = struct { experts: u32, top_k: u32, inter: u32 };
    /// Layers `start..end` run `count` times.
    pub const Loop = struct { start: u32, end: u32, count: u32 };
};

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: ?*anyopaque, len: usize) c_int;

pub const Tensor = struct {
    offset: usize,
    rows: u32,
    cols: u32,
    /// Byte length; of one expert for an expert tensor.
    nbytes: usize,
    dtype: Dtype,
    /// Zero for a tensor that is not split into experts.
    experts: u32 = 0,
    stride: usize = 0,

    /// Byte offset of this tensor's part in the slab of expert `e`.
    pub fn expertOffset(self: Tensor, e: u32) usize {
        std.debug.assert(e < self.experts);
        return self.offset + @as(usize, e) * self.stride;
    }
};

pub const File = struct {
    base: [*]align(map_align) u8,
    len: usize,
    table: Table,
    /// The JSON model description; empty in a version 1 file.
    description: []const u8,

    const Table = union(enum) { v1: []const Entry1, v2: []const Entry2 };
    const header_len = 16;

    pub fn open_(path: [*:0]const u8) !File {
        const fd = open(path, 0); // O_RDONLY
        if (fd < 0) return error.OpenFailed;
        defer _ = close(fd);
        const size = lseek(fd, 0, 2); // SEEK_END
        if (size < header_len) return error.BadFile;
        const len: usize = @intCast(size);
        // PROT_READ, MAP_PRIVATE
        const ptr = mmap(null, len, 1, 2, fd, 0) orelse return error.MapFailed;
        if (@intFromPtr(ptr) == std.math.maxInt(usize)) return error.MapFailed;
        errdefer _ = munmap(ptr, len);
        const base: [*]align(map_align) u8 = @ptrCast(@alignCast(ptr));
        const count = std.mem.readInt(u32, base[8..12], .little);
        if (std.mem.eql(u8, base[0..8], "TERN0001")) {
            return .{ .base = base, .len = len, .table = .{ .v1 = try entries(Entry1, base, len, count) }, .description = "" };
        }
        if (!std.mem.eql(u8, base[0..8], "TERN0002")) return error.BadMagic;
        if (std.mem.readInt(u32, base[12..16], .little) != page_size) return error.BadFile;
        const table = try entries(Entry2, base, len, count);
        // A 64-bit length and the JSON text follow the table.
        const at = header_len + table.len * @sizeOf(Entry2);
        if (len - at < 8) return error.BadFile;
        const json_len = std.mem.readInt(u64, base[at..][0..8], .little);
        if (json_len > len - at - 8) return error.BadFile;
        const description = base[at + 8 ..][0..@intCast(json_len)];
        return .{ .base = base, .len = len, .table = .{ .v2 = table }, .description = description };
    }

    fn entries(comptime T: type, base: [*]align(map_align) const u8, len: usize, count: u32) ![]const T {
        if (@as(u64, count) * @sizeOf(T) > len - header_len) return error.BadFile;
        const first: [*]const T = @ptrCast(@alignCast(base + header_len));
        return first[0..count];
    }

    pub fn close_(self: File) void {
        _ = munmap(self.base, self.len);
    }

    /// Parses the model description; the caller calls `deinit` on the result. The strings do not
    /// point into the mapping.
    pub fn shape(self: File, gpa: std.mem.Allocator) !std.json.Parsed(Shape) {
        if (self.description.len == 0) return error.NoModelDescription;
        return std.json.parseFromSlice(Shape, gpa, self.description, .{
            .ignore_unknown_fields = true,
            .allocate = .alloc_always,
        });
    }

    pub fn find(self: File, name: []const u8) !Tensor {
        switch (self.table) {
            inline else => |table| for (table) |*e| {
                if (std.mem.eql(u8, std.mem.sliceTo(&e.name, 0), name)) return self.tensor(e);
            },
        }
        std.debug.print("model: tensor {s} not found\n", .{name});
        return error.MissingTensor;
    }

    fn tensor(self: File, e: anytype) !Tensor {
        var t: Tensor = .{
            .offset = std.math.cast(usize, e.offset) orelse return error.BadFile,
            .nbytes = std.math.cast(usize, e.nbytes) orelse return error.BadFile,
            .rows = e.rows,
            .cols = e.cols,
            .dtype = std.enums.fromInt(Dtype, e.dtype) orelse return error.UnknownDtype,
        };
        if (t.offset > self.len or t.nbytes > self.len - t.offset) return error.BadFile;
        if (@TypeOf(e.*) == Entry2 and e.experts != 0) {
            t.experts = e.experts;
            t.stride = std.math.cast(usize, e.stride) orelse return error.BadFile;
            if (t.stride % page_size != 0 or t.nbytes > t.stride) return error.BadFile;
            const last = std.math.mul(usize, t.experts - 1, t.stride) catch return error.BadFile;
            if (last > self.len - t.offset - t.nbytes) return error.BadFile;
        }
        return t;
    }

    pub fn findFmt(self: File, comptime fmt: []const u8, args: anytype) !Tensor {
        var buf: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return self.find(name);
    }
};

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, n: usize, file: *anyopaque) usize;
extern "c" fn fclose(file: *anyopaque) c_int;
extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn testTempPath(buf: *[512]u8, name: []const u8) ![*:0]const u8 {
    const dir = if (getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
    const s = try std.fmt.bufPrint(buf, "{s}/{s}\x00", .{ dir, name });
    return @ptrCast(s.ptr);
}

fn writeTestFile(path: [*:0]const u8, data: []const u8) !void {
    const f = fopen(path, "wb") orelse return error.OpenFailed;
    defer _ = fclose(f);
    if (fwrite(data.ptr, 1, data.len, f) != data.len) return error.WriteFailed;
}

test "open_ rejects truncated entry table" {
    var pbuf: [512]u8 = undefined;
    const path = try testTempPath(&pbuf, "tern_model_trunc.tern");
    var buf: [64]u8 = @splat(0);
    @memcpy(buf[0..8], "TERN0001");
    std.mem.writeInt(u32, buf[8..12], 1000, .little);
    std.mem.writeInt(u32, buf[12..16], 16384, .little);
    try writeTestFile(path, &buf);
    defer _ = unlink(path);
    try std.testing.expectError(error.BadFile, File.open_(path));
}

test "find rejects out-of-bounds tensor offsets and sizes" {
    var pbuf: [512]u8 = undefined;
    const path = try testTempPath(&pbuf, "tern_model_oob.tern");
    var buf: [16 + 3 * @sizeOf(Entry1) + 16]u8 = @splat(0);
    @memcpy(buf[0..8], "TERN0001");
    std.mem.writeInt(u32, buf[8..12], 3, .little);
    std.mem.writeInt(u32, buf[12..16], 16384, .little);

    // Entry 0: offset past EOF.
    const e0 = 16;
    @memcpy(buf[e0 .. e0 + 4], "oob0");
    std.mem.writeInt(u64, buf[e0 + 48 .. e0 + 56], 16384, .little);
    std.mem.writeInt(u64, buf[e0 + 56 .. e0 + 64], 16, .little);

    // Entry 1: offset + nbytes overflows u64.
    const e1 = 16 + @sizeOf(Entry1);
    @memcpy(buf[e1 .. e1 + 4], "oob1");
    std.mem.writeInt(u64, buf[e1 + 48 .. e1 + 56], 16, .little);
    std.mem.writeInt(u64, buf[e1 + 56 .. e1 + 64], std.math.maxInt(u64), .little);

    // Entry 2: valid entry within file.
    const e2 = 16 + 2 * @sizeOf(Entry1);
    @memcpy(buf[e2 .. e2 + 2], "ok");
    std.mem.writeInt(u64, buf[e2 + 48 .. e2 + 56], 16 + 3 * @sizeOf(Entry1), .little);
    std.mem.writeInt(u64, buf[e2 + 56 .. e2 + 64], 16, .little);
    std.mem.writeInt(u32, buf[e2 + 64 .. e2 + 68], 4, .little);
    std.mem.writeInt(u32, buf[e2 + 68 .. e2 + 72], 2, .little);

    try writeTestFile(path, &buf);
    defer _ = unlink(path);

    const f = try File.open_(path);
    defer f.close_();
    try std.testing.expectError(error.BadFile, f.find("oob0"));
    try std.testing.expectError(error.BadFile, f.find("oob1"));
    const t = try f.find("ok");
    try std.testing.expectEqual(@as(usize, 16 + 3 * @sizeOf(Entry1)), t.offset);
    try std.testing.expectEqual(@as(u32, 4), t.rows);
    try std.testing.expectEqual(@as(u32, 2), t.cols);
}

/// A version 2 file with one fixed tensor and one MoE layer of three experts. A slab holds 64
/// bytes of `gate_up.w`, 16 of `gate_up.s`, 32 of `down.w` and 16 of `down.s`.
const TestFile = struct {
    const slab_size = 2 * page_size;
    const json =
        \\{"architecture":"test_moe","hidden":8,"inter":16,"vocab":32,"future":[1],
        \\"layers":[{"kind":"linear_attention"},{"kind":"full_attention","moe":true}],
        \\"moe":{"experts":3,"top_k":2,"inter":4},"eos_tokens":[7,9]}
    ;
    const entry_list = [_]Entry2{
        entry("embed.w", page_size, 64, .u32, 0, 0),
        entry("L1.gate_up.w", 2 * page_size, 64, .affine4_g32, 3, slab_size),
        entry("L1.gate_up.s", 2 * page_size + 64, 16, .f16, 3, slab_size),
        entry("L1.down.w", 2 * page_size + 80, 32, .affine4_g32, 3, slab_size),
        entry("L1.down.s", 2 * page_size + 112, 16, .f16, 3, slab_size),
    };
    const json_at = 16 + entry_list.len * @sizeOf(Entry2);

    bytes: [2 * page_size + 3 * slab_size]u8,

    fn entry(name: []const u8, offset: u64, nbytes: u64, dtype: Dtype, experts: u32, stride: u64) Entry2 {
        var e: Entry2 = .{
            .name = @splat(0),
            .offset = offset,
            .nbytes = nbytes,
            .rows = 4,
            .cols = 4,
            .dtype = @backingInt(dtype),
            .experts = experts,
            .stride = stride,
        };
        @memcpy(e.name[0..name.len], name);
        return e;
    }

    fn init() TestFile {
        var self: TestFile = .{ .bytes = @splat(0) };
        @memcpy(self.bytes[0..8], "TERN0002");
        std.mem.writeInt(u32, self.bytes[8..12], entry_list.len, .little);
        std.mem.writeInt(u32, self.bytes[12..16], page_size, .little);
        for (entry_list, 0..) |e, i| self.put(i, e);
        std.mem.writeInt(u64, self.bytes[json_at..][0..8], json.len, .little);
        @memcpy(self.bytes[json_at + 8 ..][0..json.len], json);
        // The first byte of every part says which expert it belongs to.
        for (0..3) |e| {
            for (entry_list[1..]) |part| self.bytes[@intCast(part.offset + e * part.stride)] = @intCast(10 + e);
        }
        return self;
    }

    fn put(self: *TestFile, i: usize, e: Entry2) void {
        @memcpy(self.bytes[16 + i * @sizeOf(Entry2) ..][0..@sizeOf(Entry2)], std.mem.asBytes(&e));
    }

    /// Writes the first `len` bytes, opens them and removes the file; the mapping stays valid.
    fn openLen(self: *const TestFile, name: []const u8, len: usize) !File {
        var pbuf: [512]u8 = undefined;
        const path = try testTempPath(&pbuf, name);
        try writeTestFile(path, self.bytes[0..len]);
        defer _ = unlink(path);
        return File.open_(path);
    }

    fn openAll(self: *const TestFile, name: []const u8) !File {
        return self.openLen(name, self.bytes.len);
    }
};

test "the entries have the sizes the format names" {
    try std.testing.expectEqual(80, @sizeOf(Entry1));
    try std.testing.expectEqual(88, @sizeOf(Entry2));
    try std.testing.expectEqual(76, @offsetOf(Entry2, "experts"));
    try std.testing.expectEqual(80, @offsetOf(Entry2, "stride"));
}

test "a version 2 file gives fixed tensors, expert offsets and aligned slabs" {
    const data = TestFile.init();
    const f = try data.openAll("tern_model_v2.tern");
    defer f.close_();

    const fixed = try f.find("embed.w");
    try std.testing.expectEqual(0, fixed.experts);
    try std.testing.expectEqual(page_size, fixed.offset);
    try std.testing.expectEqual(64, fixed.nbytes);

    const gate = try f.findFmt("L{d}.gate_up.w", .{1});
    try std.testing.expectEqual(Dtype.affine4_g32, gate.dtype);
    try std.testing.expectEqual(3, gate.experts);
    for (0..3) |i| {
        const e: u32 = @intCast(i);
        // The slab starts on a page, and every part of expert `e` is inside it.
        const slab = gate.expertOffset(e);
        try std.testing.expectEqual(2 * page_size + i * TestFile.slab_size, slab);
        for ([_][]const u8{ "L1.gate_up.w", "L1.gate_up.s", "L1.down.w", "L1.down.s" }) |name| {
            const part = try f.find(name);
            const at = part.expertOffset(e);
            try std.testing.expect(at >= slab and at + part.nbytes <= slab + TestFile.slab_size);
            try std.testing.expectEqual(10 + i, f.base[at]);
        }
    }
}

test "the model description of a version 2 file is parsed" {
    const data = TestFile.init();
    const f = try data.openAll("tern_model_shape.tern");
    defer f.close_();
    const parsed = try f.shape(std.testing.allocator);
    defer parsed.deinit();
    const shape = parsed.value;
    try std.testing.expectEqualStrings("test_moe", shape.architecture);
    try std.testing.expectEqual(2, shape.layers.len);
    try std.testing.expectEqual(Shape.Kind.linear_attention, shape.layers[0].kind);
    try std.testing.expect(!shape.layers[0].moe and shape.layers[1].moe);
    try std.testing.expectEqual(Shape.Moe{ .experts = 3, .top_k = 2, .inter = 4 }, shape.moe.?);
    try std.testing.expectEqual(null, shape.loop);
    try std.testing.expectEqualSlices(u32, &.{ 7, 9 }, shape.eos_tokens);
}

test "a version 1 file still opens and has no experts and no description" {
    var data: TestFile = .{ .bytes = @splat(0) };
    @memcpy(data.bytes[0..8], "TERN0001");
    std.mem.writeInt(u32, data.bytes[8..12], 2, .little);
    std.mem.writeInt(u32, data.bytes[12..16], page_size, .little);
    for ([_][]const u8{ "embed.w", "embed.s" }, 0..) |name, i| {
        var e = std.mem.zeroes(Entry1);
        @memcpy(e.name[0..name.len], name);
        e.offset = (i + 1) * page_size;
        e.nbytes = 32;
        e.rows = 2;
        e.cols = 4;
        e.dtype = @intCast(i);
        @memcpy(data.bytes[16 + i * @sizeOf(Entry1) ..][0..@sizeOf(Entry1)], std.mem.asBytes(&e));
    }
    const f = try data.openAll("tern_model_v1.tern");
    defer f.close_();
    const t = try f.find("embed.s");
    try std.testing.expectEqual(Tensor{ .offset = 2 * page_size, .rows = 2, .cols = 4, .nbytes = 32, .dtype = .f16 }, t);
    try std.testing.expectError(error.NoModelDescription, f.shape(std.testing.allocator));
}

test "broken version 2 headers are rejected" {
    var data = TestFile.init();
    // The file ends inside the table, before the description length, inside the description.
    for ([_]usize{ 16 + @sizeOf(Entry2), TestFile.json_at + 4, TestFile.json_at + 8 + 10 }) |len| {
        try std.testing.expectError(error.BadFile, data.openLen("tern_model_short.tern", len));
    }
    std.mem.writeInt(u64, data.bytes[TestFile.json_at..][0..8], std.math.maxInt(u64), .little);
    try std.testing.expectError(error.BadFile, data.openAll("tern_model_json.tern"));
    data = .init();
    std.mem.writeInt(u32, data.bytes[12..16], 4096, .little);
    try std.testing.expectError(error.BadFile, data.openAll("tern_model_page.tern"));
}

test "broken expert entries are rejected" {
    const at = 2 * page_size;
    const cases = [_]Entry2{
        // The stride is not a multiple of the page size.
        TestFile.entry("x", at, 64, .u32, 3, page_size + 16),
        // One expert is longer than its slab.
        TestFile.entry("x", page_size, page_size + 4, .u32, 2, page_size),
        // The last expert is past the end, by one slab and by an overflowing product.
        TestFile.entry("x", at, 64, .u32, 4, TestFile.slab_size),
        TestFile.entry("x", at, 64, .u32, 3, @as(u64, 1) << 63),
    };
    for (cases) |case| {
        var data = TestFile.init();
        data.put(1, case);
        const f = try data.openAll("tern_model_expert.tern");
        defer f.close_();
        try std.testing.expectError(error.BadFile, f.find("x"));
    }
    var data = TestFile.init();
    var unknown = TestFile.entry("x", at, 64, .u32, 3, page_size);
    unknown.dtype = 99;
    data.put(1, unknown);
    const f = try data.openAll("tern_model_dtype.tern");
    defer f.close_();
    try std.testing.expectError(error.UnknownDtype, f.find("x"));
}
