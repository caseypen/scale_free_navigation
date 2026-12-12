"""Decode numeric waypoint constants from official DynaBARN plugins."""

import re
import struct
import subprocess


def read_binary_metadata(*command):
    try:
        return subprocess.check_output(command, text=True)
    except FileNotFoundError as error:
        raise RuntimeError("DynaBARN assets require GNU binutils (nm, readelf, and objdump)") from error


def keyframes(path):
    """Read constants from the x86-64 compiler's Load method without loading it."""
    symbol = [line.split(maxsplit=3) for line in read_binary_metadata("nm", "-C", "-S", "--defined-only", path).splitlines()
              if re.search(r"gazebo::obs_\d+::Load\(", line)]
    assert len(symbol) == 1, path
    start, length = (int(value, 16) for value in symbol[0][:2])
    sections = read_binary_metadata("readelf", "-SW", path)
    region = re.search(r"\s\.rodata\s+PROGBITS\s+(\w+)\s+(\w+)\s+(\w+)\s", sections)
    address, file_offset, size = (int(value, 16) for value in region.groups())
    assembly = read_binary_metadata("objdump", "-dwC", f"--start-address={start}", f"--stop-address={start + length}", path)
    blob = path.read_bytes()
    registers, stack, pointers = {}, {}, {}
    timeline, centers = [], []
    duration = None
    for line in assembly.splitlines():
        columns = line.split("\t", maxsplit=2)
        if len(columns) != 3:
            continue
        instruction, _, annotation = columns[2].partition("#")
        fields = instruction.split(maxsplit=1)
        if len(fields) != 2:
            continue
        op, operands = fields
        args = operands.replace(" ", "").split(",")
        if op in ("movsd", "mov", "movq", "movabs") and len(args) == 2:
            source, destination = args
            if "(%rip)" in source and destination in ("%rax", "%xmm0"):
                location = int(annotation.split()[0], 16)
                if address <= location <= address + size - 8:
                    registers[destination] = struct.unpack_from("<d", blob, file_offset + location - address)[0]
                else:
                    registers.pop(destination, None)
            elif source.startswith("$0x") and destination == "%rax":
                registers[destination] = struct.unpack("<d", struct.pack("<Q", int(source[1:], 16)))[0]
            elif destination.endswith("(%rbp)"):
                stack[destination] = registers.get(source)
            elif destination in ("%rax", "%xmm0"):
                registers[destination] = stack.get(source, registers.get(source))
        elif op == "pxor" and args == ["%xmm0", "%xmm0"]:
            registers["%xmm0"] = 0.
        elif op == "lea" and len(args) == 2:
            source, destination = args
            pointers[destination] = source
        elif op.startswith("call"):
            if "PoseAnimation::PoseAnimation(" in operands:
                duration = registers["%xmm0"]
            elif "PoseAnimation::CreateKeyFrame(" in operands:
                timeline.append(registers["%xmm0"])
            elif "Vector3<double>::Vector3(double const&" in operands:
                assert len(centers) + 1 == len(timeline), path
                xyz = [stack[pointers[register]] for register in ("%rsi", "%rdx", "%rcx")]
                assert xyz[2] == 0. and all(-10.001 <= value <= 10.001 for value in xyz[:2]), (path, xyz)
                centers.append(xyz[:2])
            registers.clear()
            pointers.clear()
    assert len(timeline) == len(centers) >= 2 and timeline[0] == 0. and timeline[-1] == duration, path
    assert all(right >= left for left, right in zip(timeline, timeline[1:])), path
    return [[t, *xy] for t, xy in zip(timeline, centers)]
