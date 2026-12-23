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

const Entry = extern struct {
    name: [48]u8,
    offset: u64,
    nbytes: u64,
    rows: u32,
    cols: u32,
    dtype: u32,
    _pad: u32,
};

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: ?*anyopaque, len: usize) c_int;

pub const Tensor = struct { offset: usize, rows: u32, cols: u32 };

pub const File = struct {
    base: [*]align(16384) u8,
    len: usize,
    entries: []const Entry,

    pub fn open_(path: [*:0]const u8) !File {
        const fd = open(path, 0); // O_RDONLY
        if (fd < 0) return error.OpenFailed;
        defer _ = close(fd);
        const size = lseek(fd, 0, 2); // SEEK_END
        if (size < 16) return error.BadFile;
        const len: usize = @intCast(size);
        // PROT_READ, MAP_PRIVATE
        const ptr = mmap(null, len, 1, 2, fd, 0) orelse return error.MapFailed;
        if (@intFromPtr(ptr) == std.math.maxInt(usize)) return error.MapFailed;
        errdefer _ = munmap(ptr, len);
        const base: [*]align(16384) u8 = @ptrCast(@alignCast(ptr));
        if (!std.mem.eql(u8, base[0..8], "TERN0001")) return error.BadMagic;
        const count = std.mem.readInt(u32, base[8..12], .little);
        const table_bytes = @as(u64, count) * @sizeOf(Entry);
        if (table_bytes > len - 16) return error.BadFile;
        const table: [*]const Entry = @ptrCast(@alignCast(base + 16));
        return .{ .base = base, .len = len, .entries = table[0..count] };
    }

    pub fn close_(self: File) void {
        _ = munmap(self.base, self.len);
    }

    pub fn find(self: File, name: []const u8) !Tensor {
        for (self.entries) |*e| {
            const stored = std.mem.sliceTo(&e.name, 0);
            if (std.mem.eql(u8, stored, name)) {
                const off = std.math.cast(usize, e.offset) orelse return error.BadFile;
                const nbytes = std.math.cast(usize, e.nbytes) orelse return error.BadFile;
                if (off > self.len or nbytes > self.len - off) return error.BadFile;
                return .{ .offset = off, .rows = e.rows, .cols = e.cols };
            }
        }
        std.debug.print("model: tensor {s} not found\n", .{name});
        return error.MissingTensor;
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
    var buf: [16 + 3 * @sizeOf(Entry) + 16]u8 = @splat(0);
    @memcpy(buf[0..8], "TERN0001");
    std.mem.writeInt(u32, buf[8..12], 3, .little);
    std.mem.writeInt(u32, buf[12..16], 16384, .little);

    // Entry 0: offset past EOF.
    const e0 = 16;
    @memcpy(buf[e0 .. e0 + 4], "oob0");
    std.mem.writeInt(u64, buf[e0 + 48 .. e0 + 56], 16384, .little);
    std.mem.writeInt(u64, buf[e0 + 56 .. e0 + 64], 16, .little);

    // Entry 1: offset + nbytes overflows u64.
    const e1 = 16 + @sizeOf(Entry);
    @memcpy(buf[e1 .. e1 + 4], "oob1");
    std.mem.writeInt(u64, buf[e1 + 48 .. e1 + 56], 16, .little);
    std.mem.writeInt(u64, buf[e1 + 56 .. e1 + 64], std.math.maxInt(u64), .little);

    // Entry 2: valid entry within file.
    const e2 = 16 + 2 * @sizeOf(Entry);
    @memcpy(buf[e2 .. e2 + 2], "ok");
    std.mem.writeInt(u64, buf[e2 + 48 .. e2 + 56], 16 + 3 * @sizeOf(Entry), .little);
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
    try std.testing.expectEqual(@as(usize, 16 + 3 * @sizeOf(Entry)), t.offset);
    try std.testing.expectEqual(@as(u32, 4), t.rows);
    try std.testing.expectEqual(@as(u32, 2), t.cols);
}
