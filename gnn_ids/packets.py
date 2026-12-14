"""One file is one uninterrupted observation. Packet time in microseconds, never flow ends."""
import csv
import gzip
import ipaddress
from functools import lru_cache
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .b0_format import US
from .common import is_gzip

FORMAT = "gnn-ids.packet-bins/1"
MAX_TIME = 253402300799 * US
MAX_ROWS = 15_000_000


@dataclass(frozen=True)
class Recording:
    first: int
    last: int
    ips: tuple
    sec: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    counts: np.ndarray

    @property
    def begin(self):
        return (self.first + US - 1) // US + 330

    @property
    def end(self):
        return self.last // US

    def check(self):
        if not 0 <= self.first <= self.last <= MAX_TIME:
            raise ValueError("Неверные границы записи")
        if self.begin > self.end:
            raise ValueError("Короткая запись. Требуется 330 с непрерывного прогрева.")
        n = len(self.sec)
        if not n or n > MAX_ROWS or not self.ips or len(set(self.ips)) != len(self.ips):
            raise ValueError("Пустая или слишком большая запись либо повтор IP в словаре")
        if any(str(ipaddress.ip_address(s)) != s for s in self.ips):
            raise ValueError("Неверное представление IP")
        for a in (self.sec, self.src, self.dst, self.counts):
            if a.dtype.kind != "i" or a.shape != ((n, 2) if a is self.counts else (n,)):
                raise ValueError("Повреждена форма или тип массива пакетов")
        if (np.any(self.sec[1:] < self.sec[:-1]) or int(self.sec[0]) < (self.first+US-1)//US
                or int(self.sec[-1]) > (self.last+US-1)//US
                or min(self.src.min(), self.dst.min()) < 0
                or max(self.src.max(), self.dst.max()) >= len(self.ips)
                or self.counts[:, 0].min() <= 0 or self.counts[:, 1].min() <= 0
                or self.counts.max() > np.iinfo(np.int64).max // n):
            raise ValueError("Нарушен порядок секунд, границы, адреса или счётчики пакетов")
        return self

    def save(self, path):
        self.check()
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, format=FORMAT, first_us=self.first, last_us=self.last,
                                ips=self.ips, sec=self.sec, src=self.src, dst=self.dst, counts=self.counts)


def read_bins(path):
    fields = {"format", "first_us", "last_us", "ips", "sec", "src", "dst", "counts"}
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) != len(fields) or set(archive.namelist()) != {k+".npy" for k in fields}
                or sum(f.file_size for f in entries) > 1_200_000_000):
            raise ValueError("Ожидается пакетная запись gnn-ids.packet-bins/1")
        for entry in entries:
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, _, dtype = header(stream)
                import math
                if (dtype.kind not in "iU" or len(shape) > 2 or math.prod(shape) > 2*MAX_ROWS
                        or any(k < 0 for k in shape)
                        or math.prod(shape)*dtype.itemsize + stream.tell() != entry.file_size):
                    raise ValueError("Повреждён массив в пакетной записи")
    with np.load(path, allow_pickle=False) as z:
        if (z["format"].item() != FORMAT or z["ips"].ndim != 1 or z["ips"].dtype.kind != "U"
                or any(z[k].shape != () or z[k].dtype.kind!="i" for k in ("first_us","last_us"))):
            raise ValueError("Несовместимая версия записи")
        rec = Recording(int(z["first_us"].item()), int(z["last_us"].item()),
                        tuple(map(str, z["ips"])), z["sec"], z["src"], z["dst"], z["counts"]).check()
    # A bin already aggregates every packet of the ordered pair in that second.
    # Repeated raw packets remain legal in CSV/PCAP.
    a = 0
    while a < len(rec.sec):
        b = min(a+65536, len(rec.sec))
        b = np.searchsorted(rec.sec, rec.sec[b-1], side="right")
        order = np.lexsort((rec.dst[a:b],rec.src[a:b],rec.sec[a:b]))+a
        if np.any((np.diff(rec.sec[order])==0) & (np.diff(rec.src[order])==0)
                  & (np.diff(rec.dst[order])==0)):
            raise ValueError("Повтор сводки одной направленной пары за секунду")
        a = b
    return rec


def csv_packets(stream):
    @lru_cache(maxsize=8192)
    def canonical(value):
        return str(ipaddress.ip_address(value))

    reader = csv.DictReader(stream)
    expected = ("timestamp_us", "src", "dst", "bytes")
    if not reader.fieldnames or set(reader.fieldnames) != set(expected) or len(reader.fieldnames) != 4:
        raise ValueError("Нужны отдельные пакеты timestamp_us,src,dst,bytes. Итоги потоков end_us несовместимы.")
    for i, r in enumerate(reader, 2):
        try:
            if None in r or not r["timestamp_us"].isdecimal() or not r["bytes"].isdecimal():
                raise ValueError
            yield int(r["timestamp_us"]), canonical(r["src"]), canonical(r["dst"]), int(r["bytes"])
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"Ошибочная строка пакета {i}") from exc


def endpoints(data, link):
    """Ethernet (including 802.1Q), Linux cooked v1/v2 or raw IP."""
    if link in (1, 113, 276):
        off = {1:14, 113:16, 276:20}[link]
        if len(data) < off:
            raise ValueError("Обрезан заголовок канального уровня")
        typ = int.from_bytes(data[:2] if link == 276 else data[off-2:off], "big")
        while typ in (0x8100, 0x88A8, 0x9100):
            if len(data) < off+4:
                raise ValueError("Обрезан VLAN")
            typ = int.from_bytes(data[off+2:off+4], "big")
            off += 4
        if typ not in (2048, 34525):
            return None, None
    else:
        off = 0
        typ = None
    version = data[off] >> 4 if len(data) > off else None
    if (version == 4 and len(data) >= off+20 and typ in (None, 2048)
            and 5 <= data[off] & 15 <= (len(data)-off)//4):
        return data[off+12:off+16], data[off+16:off+20]
    if version == 6 and len(data) >= off+40 and typ in (None, 34525):
        return data[off+8:off+24], data[off+24:off+40]
    raise ValueError("Некорректный или неполный заголовок IP")


def pcapng_packets(f, magic):
    """Read section, interface and enhanced packet blocks, without trusting length fields."""
    interfaces = []
    while magic:
        header = f.read(8)
        if len(header) != 8:
            raise ValueError("Обрезан блок PCAPNG")
        if magic == b"\x0a\x0d\x0d\x0a":
            order = {b"\x4d\x3c\x2b\x1a":"<",b"\x1a\x2b\x3c\x4d":">"}.get(header[4:])
            if order is None:
                raise ValueError("Некорректный порядок байтов PCAPNG")
            interfaces.clear()
        kind, length = struct.unpack(order+"II",magic+header[:4])
        if not 16 <= length <= 16_778_240 or length % 4:
            raise ValueError("Некорректный размер блока PCAPNG")
        body = header[4:] + f.read(length-12)
        if len(body)!=length-8 or struct.unpack(order+"I",body[-4:])[0]!=length:
            raise ValueError("Неполный блок PCAPNG")
        body = body[:-4]
        if kind == 1:
            link,_,snap = struct.unpack_from(order+"HHI", body)
            if link not in (1,101,113,276,228,229):
                raise ValueError("Неподдерживаемый канал PCAPNG")
            scale, offset, pos = US,0,8
            while pos < len(body):
                k,n = struct.unpack_from(order+"HH",body,pos)
                pos += 4
                if k==0:
                    break
                if pos+n > len(body) or (k==9 and n!=1) or (k==14 and n!=8):
                    raise ValueError("Некорректная опция PCAPNG")
                if k==9:
                    power = body[pos]
                    scale = (2 if power & 128 else 10)**(power & 127)
                elif k==14:
                    offset, = struct.unpack_from(order+"q",body,pos)
                pos += (n+3)&~3
            interfaces.append((link, scale, offset, snap))
        elif kind == 6:
            iface,hi,lo,n,wire = struct.unpack_from(order+"IIIII",body)
            if iface >= len(interfaces) or not n or n>min(wire,len(body)-20):
                raise ValueError("Неверные параметры пакета PCAPNG")
            link, scale, offset, snap = interfaces[iface]
            if snap and n>snap:
                raise ValueError("Длина пакета больше snaplen")
            stamp = (((hi<<32)+lo)*US+scale-1)//scale+offset*US
            a,b = endpoints(body[20:20+n],link)
            yield stamp,a,b,wire
        elif kind in (2,3):
            raise ValueError("Нужны пакеты PCAPNG с отметками времени в формате EPB")
        magic = f.read(4)


def pcap_packets(f):
    order = {bytes.fromhex(k):v for k,v in (("d4c3b2a1","<"), ("a1b2c3d4",">"),
                                            ("4d3cb2a1","<"), ("a1b23c4d",">"))}
    magic = f.read(4)
    if magic == b"\x0a\x0d\x0d\x0a":
        yield from pcapng_packets(f, magic)
        return
    if magic not in order:
        raise ValueError("Нужен PCAP или PCAPNG")
    scale = 1000 if magic.hex() in ("4d3cb2a1", "a1b23c4d") else 1
    major, minor, _, _, cap, link = struct.unpack(order[magic]+"HHIIII", f.read(20))
    link &= 65535
    if (major, minor) != (2, 4) or link not in (1, 101, 113, 276, 228, 229):
        raise ValueError(f"Неподдерживаемый PCAP или тип канала {link}")
    unpack = struct.Struct(order[magic]+"IIII").unpack
    while head := f.read(16):
        sec, sub, n, wire = unpack(head)
        if n > min(cap, wire, 16_777_216) or sub >= US*scale or not n:
            raise ValueError("Неверная длина или время пакета PCAP")
        data = f.read(n)
        if len(data) != n:
            raise ValueError("PCAP оборван внутри пакета")
        src, dst = endpoints(data, link)
        yield sec*US + (sub+scale-1)//scale, src, dst, wire


def aggregate(it, check, progress, *, raw=False):
    """Keep one counter per second and ordered endpoint pair, including duplicate packets."""
    import array
    addresses, bucket = {}, {}
    first = last = second = None
    sec, src, dst, packets, sizes = (array.array(c) for c in "qiiqq")

    def flush():
        for (a, b), (num, size) in bucket.items():
            sec.append(second)
            src.append(a)
            dst.append(b)
            packets.append(num)
            sizes.append(size)
        bucket.clear()
        if len(sec) > MAX_ROWS:
            raise ValueError("Слишком большая запись. Выберите меньший непрерывный участок.")

    for i, (stamp, a, b, size) in enumerate(it):
        if i % 32768 == 0:
            check()
            progress(f"Чтение · {i:,} пакетов")
        if not 0 <= stamp <= MAX_TIME or not 0 < size <= 0xffffffff:
            raise ValueError(f"Неверное время или длина пакета {i+1}")
        if first is None:
            first = stamp
        t = (stamp+US-1)//US
        if second is not None and t < second:
            raise ValueError(f"Пакет {i+1} попал в уже закрытую секунду. Отсортируйте запись.")
        if second != t:
            flush()
            second = t
        first = min(first, stamp)
        last = max(last or stamp, stamp)
        if a is None:
            continue
        key = (addresses.setdefault(a,len(addresses)),addresses.setdefault(b,len(addresses)))
        pair = bucket.setdefault(key,[0,0])
        pair[0] += 1
        pair[1] += size
    flush()
    if not sec:
        raise ValueError("Запись не содержит пакетов IP")
    ips = tuple(str(ipaddress.ip_address(x)) for x in addresses) if raw else tuple(addresses)
    return Recording(first, last, ips, np.asarray(sec), np.asarray(src), np.asarray(dst),
                     np.column_stack((packets,sizes))).check()


def read_record(path, check=lambda: None, progress=lambda message: None):
    path = Path(path)
    check()
    name = path.name.lower()
    try:
        if name.endswith(".npz"):
            return read_bins(path)
        op = gzip.open if is_gzip(path) else open
        short = name.removesuffix(".gz")
        if short.endswith(".csv"):
            with op(path, "rt", encoding="utf-8-sig", newline="") as f:
                return aggregate(csv_packets(f), check, progress)
        if short.endswith((".pcap", ".pcapng", ".cap")):
            with op(path, "rb") as f:
                return aggregate(pcap_packets(f), check, progress, raw=True)
        raise ValueError("Выберите PCAP, пакетный CSV или пакетный NPZ")
    except (zipfile.BadZipFile, EOFError, struct.error, OSError) as exc:
        raise ValueError(f"Не удалось прочитать запись {path.name}. {exc}") from exc
