from __future__ import annotations

import cv2
import hashlib
import struct
import time
import numpy as np

from enum import IntEnum
from loguru import logger
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Dict, List, Optional, Tuple
from turbojpeg import TurboJPEG, TJPF_BGR, TJSAMP_420

CACHELINE_SIZE = 64
ALIGNMENT = 64

DEFAULT_DDS_SHM_SIZE = 4096
DEFAULT_IMAGE_SHM_SIZE = 1920 * 1080 * 3 + 4096

MAX_SCHEMA_NAME_LENGTH = 128

SCHEMA_MAGIC = 0x44534432
SCHEMA_VERSION = 1

DTYPE_TO_ID: Dict[np.dtype, int] = {
    np.dtype(np.uint8): 1,
    np.dtype(np.int8): 2,
    np.dtype(np.uint16): 3,
    np.dtype(np.int16): 4,
    np.dtype(np.uint32): 5,
    np.dtype(np.int32): 6,
    np.dtype(np.uint64): 7,
    np.dtype(np.int64): 8,
    np.dtype(np.float32): 9,
    np.dtype(np.float64): 10,
    np.dtype(np.bool_): 11,
}
ID_TO_DTYPE: Dict[int, np.dtype] = {v: k for k, v in DTYPE_TO_ID.items()}

GLOBAL_HEADER = struct.Struct("<I Q I 48x")
GLOBAL_HEADER_SIZE = 64

DDS_SCHEMA_HEADER = struct.Struct("<I I Q I I Q")
DDS_SCHEMA_HEADER_SIZE = DDS_SCHEMA_HEADER.size

DDS_FIELD_META = struct.Struct("<IIIIIIQQ")
DDS_FIELD_META_SIZE = DDS_FIELD_META.size

IMAGE_HEADER = struct.Struct("<HHBBHI")
IMAGE_HEADER_SIZE = IMAGE_HEADER.size

_JPEG = TurboJPEG()


_GLOBAL_HEADER_UNPACK = GLOBAL_HEADER.unpack_from
_GLOBAL_HEADER_PACK = GLOBAL_HEADER.pack_into
_DDS_SCHEMA_HEADER_UNPACK = DDS_SCHEMA_HEADER.unpack_from
_DDS_SCHEMA_HEADER_PACK = DDS_SCHEMA_HEADER.pack_into
_DDS_FIELD_META_PACK = DDS_FIELD_META.pack_into
_IMAGE_HEADER_UNPACK = IMAGE_HEADER.unpack_from
_IMAGE_HEADER_PACK = IMAGE_HEADER.pack_into
_IMAGE_HEADER_PACK_PLAIN = IMAGE_HEADER.pack

_MONOTONIC_NS = time.monotonic_ns
_NP_COPYTO = np.copyto
_NP_FROMBUFFER = np.frombuffer
_NP_ASCONTIG = np.ascontiguousarray
_UINT8 = np.dtype(np.uint8)


class SlotType(IntEnum):
    DDS = 1
    IMAGE = 2


class EncodingType(IntEnum):
    RAW = 0
    JPEG = 1
    WEBP = 2


_SLOT_DDS = 1
_SLOT_IMAGE = 2
_ENC_RAW = 0
_ENC_JPEG = 1
_ENC_WEBP = 2


@dataclass(slots=True)
class EncodedImage:
    encoding: EncodingType
    height: int
    width: int
    channels: int
    data: bytes
    timestamp: int = 0

    def to_wire(self) -> bytes:
        return _IMAGE_HEADER_PACK_PLAIN(self.height, self.width, self.channels, int(self.encoding), 0, len(self.data)) + self.data

    @classmethod
    def from_wire(cls, blob: bytes) -> "EncodedImage":
        mv = memoryview(blob)
        height, width, channels, encoding, _, data_size = _IMAGE_HEADER_UNPACK(mv, 0)
        start = IMAGE_HEADER_SIZE
        return cls(
            EncodingType(encoding),
            height,
            width,
            channels,
            bytes(mv[start : start + data_size]),
            0,
        )

    def decode(self) -> Optional[np.ndarray]:
        enc = int(self.encoding)
        if enc == _ENC_RAW:
            return _NP_FROMBUFFER(self.data, dtype=_UINT8).reshape(self.height, self.width, self.channels).copy()
        if enc == _ENC_JPEG:
            return _JPEG.decode(self.data)
        if enc == _ENC_WEBP:
            return cv2.imdecode(_NP_FROMBUFFER(self.data, dtype=_UINT8), cv2.IMREAD_COLOR)
        logger.error(f"【EncodedImage】 Unsupported encoding type '{enc}'.")
        return None


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def compute_schema_hash(schema_definition: Dict[str, Tuple[np.dtype, Tuple[int, ...]]]) -> int:
    h = hashlib.sha256()
    for key in sorted(schema_definition.keys()):
        dtype, shape = schema_definition[key]
        h.update(key.encode("utf-8"))
        h.update(dtype.str.encode("ascii"))
        h.update(str(tuple(shape)).encode())
    return int.from_bytes(h.digest()[:8], byteorder="little", signed=False)


def shm_open_or_create(name: str, size: int) -> Tuple[shared_memory.SharedMemory, bool]:
    try:
        return shared_memory.SharedMemory(name=name), False
    except FileNotFoundError:
        return shared_memory.SharedMemory(create=True, size=size, name=name), True


@dataclass(slots=True)
class DDSFieldMeta:
    name: str
    dtype: np.dtype
    shape: Tuple[int, ...]
    offset: int
    nbytes: int

    @property
    def ndim(self) -> int:
        return len(self.shape)


class DDSSchema:

    __slots__ = ("_definition", "_hash", "_fields", "_payload_size", "_field_index")

    def __init__(self, fields: Dict[str, Tuple[np.dtype, Tuple[int, ...]]]) -> None:
        if not fields:
            logger.error("【DDSSchema】 DDS schema cannot be empty.")

        self._definition = fields
        self._hash = compute_schema_hash(fields)
        self._fields: List[DDSFieldMeta] = []
        self._field_index: Dict[str, DDSFieldMeta] = {}
        self._payload_size = 0
        current_offset = 0

        for name, (dtype, shape) in fields.items():
            dtype = np.dtype(dtype)
            element_count = int(np.prod(shape))
            nbytes = element_count * dtype.itemsize
            current_offset = align_up(current_offset)
            field = DDSFieldMeta(
                name=name,
                dtype=dtype,
                shape=tuple(shape),
                offset=current_offset,
                nbytes=nbytes,
            )
            self._fields.append(field)
            self._field_index[name] = field
            current_offset += nbytes

        self._payload_size = align_up(current_offset)

    @property
    def hash(self) -> int:
        return self._hash

    @property
    def payload_size(self) -> int:
        return self._payload_size

    @property
    def fields(self) -> List[DDSFieldMeta]:
        return self._fields

    @property
    def num_fields(self) -> int:
        return len(self._fields)

    def get_field(self, name: str) -> DDSFieldMeta:
        field = self._field_index.get(name)
        if field is None:
            logger.error(f"【DDSSchema】 Field '{name}' not found in schema.")
        return field

    def has_field(self, name: str) -> bool:
        return name in self._field_index


class DDSSlot:

    __slots__ = (
        "name",
        "schema",
        "_shm",
        "_created",
        "_buf",
        "_size",
        "_payload_offset",
        "_views",
        "_initialized",
        "_fields",
        "_write_plan",
    )

    def __init__(self, name: str, schema: DDSSchema, shm_size: int = DEFAULT_DDS_SHM_SIZE) -> None:
        self.name = name
        self.schema = schema

        required_size = self._calculate_required_size()
        shm_size = max(shm_size, required_size)

        self._shm, self._created = shm_open_or_create(name=name, size=shm_size)
        self._buf = self._shm.buf
        self._size = self._shm.size
        self._payload_offset: int = 0
        self._views: Dict[str, np.ndarray] = {}
        self._initialized: bool = False
        self._fields: List[DDSFieldMeta] = schema.fields
        self._write_plan: Tuple = ()

        if self._created:
            self._initialize_slot()

        self._attach_slot()

    def _calculate_required_size(self) -> int:
        metadata_size = len(self.schema.fields) * DDS_FIELD_META_SIZE
        payload_offset = align_up(GLOBAL_HEADER_SIZE + DDS_SCHEMA_HEADER_SIZE + metadata_size)
        total_size = payload_offset + self.schema.payload_size
        return align_up(total_size)

    def _initialize_slot(self) -> None:
        metadata_offset = GLOBAL_HEADER_SIZE + DDS_SCHEMA_HEADER_SIZE
        payload_offset = align_up(metadata_offset + len(self._fields) * DDS_FIELD_META_SIZE)
        self._payload_offset = payload_offset

        _DDS_SCHEMA_HEADER_PACK(
            self._buf,
            GLOBAL_HEADER_SIZE,
            SCHEMA_MAGIC,
            SCHEMA_VERSION,
            self.schema.hash,
            self.schema.num_fields,
            payload_offset,
            self.schema.payload_size,
        )

        buf = self._buf
        for idx, field in enumerate(self._fields):
            base = metadata_offset + idx * DDS_FIELD_META_SIZE
            shape = (list(field.shape) + [0, 0, 0, 0])[:4]
            _DDS_FIELD_META_PACK(
                buf,
                base,
                DTYPE_TO_ID[field.dtype],
                field.ndim,
                shape[0],
                shape[1],
                shape[2],
                shape[3],
                field.offset,
                field.nbytes,
            )

        _GLOBAL_HEADER_PACK(buf, 0, 0, 0, _SLOT_DDS)

    def _attach_slot(self) -> None:
        magic, version, schema_hash, _, payload_offset, _ = _DDS_SCHEMA_HEADER_UNPACK(self._buf, GLOBAL_HEADER_SIZE)

        if magic != SCHEMA_MAGIC:
            logger.error(f"【DDSSlot:{self.name}】 Invalid schema magic.")
        if version != SCHEMA_VERSION:
            logger.error(f"【DDSSlot:{self.name}】 Unsupported schema version.")
        if schema_hash != self.schema.hash:
            logger.error(f"【DDSSlot:{self.name}】 Schema hash mismatch.")

        self._payload_offset = payload_offset
        self._build_views()
        self._initialized = True

    def _build_views(self) -> None:
        views: Dict[str, np.ndarray] = {}
        buf = self._buf
        base = self._payload_offset

        for field in self._fields:
            views[field.name] = np.ndarray(
                shape=field.shape,
                dtype=field.dtype,
                buffer=buf,
                offset=base + field.offset,
            )

        self._views = views
        self._write_plan = tuple((views[f.name], f.name) for f in self._fields)

    def write(self, data: Dict[str, np.ndarray]) -> bool:
        if not self._initialized:
            return False

        buf = self._buf
        plan = self._write_plan
        pack = _GLOBAL_HEADER_PACK
        copyto = _NP_COPYTO

        try:
            seq = _GLOBAL_HEADER_UNPACK(buf, 0)[0]
            timestamp = _MONOTONIC_NS()

            pack(buf, 0, seq + 1, timestamp, _SLOT_DDS)

            for view, name in plan:
                copyto(view, data[name], casting="no")

            pack(buf, 0, seq + 2, timestamp, _SLOT_DDS)
            return True

        except Exception:
            logger.exception(f"【DDSSlot:{self.name}】 Write failed.")
            return False

    def read(self) -> Optional[Dict[str, np.ndarray]]:
        if not self._initialized:
            return None

        buf = self._buf
        unpack = _GLOBAL_HEADER_UNPACK
        views = self._views

        while True:
            hdr = unpack(buf, 0)
            seq1 = hdr[0]
            if seq1 & 1:
                continue
            if seq1 == unpack(buf, 0)[0]:
                return views if hdr[1] else None

    def get_timestamp(self) -> int:
        return _GLOBAL_HEADER_UNPACK(self._buf, 0)[1]

    def close(self, unlink: bool = True) -> None:
        try:
            self._shm.close()
        except Exception:
            pass
        if unlink:
            try:
                self._shm.unlink()
            except Exception:
                pass

    def __enter__(self) -> "DDSSlot":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ImageSlot:

    __slots__ = (
        "name",
        "_encoding",
        "_encoding_id",
        "_jpeg_quality",
        "_webp_quality",
        "_shm",
        "_created",
        "_buf",
        "_size",
        "_payload_offset",
        "_cached_timestamp",
        "_cached_image",
        "_cached_enc_timestamp",
        "_cached_enc_frame",
    )

    def __init__(
        self,
        name: str,
        shm_size: int = DEFAULT_IMAGE_SHM_SIZE,
        encoding: EncodingType = EncodingType.RAW,
        jpeg_quality: int = 80,
        webp_quality: int = 75,
    ) -> None:
        self.name = name
        self._encoding = encoding
        self._encoding_id = int(encoding)
        self._jpeg_quality = jpeg_quality
        self._webp_quality = webp_quality

        self._shm, self._created = shm_open_or_create(name=name, size=shm_size)
        self._buf = self._shm.buf
        self._size = self._shm.size
        self._payload_offset = align_up(GLOBAL_HEADER_SIZE)
        self._cached_timestamp: int = 0
        self._cached_image: Optional[np.ndarray] = None
        self._cached_enc_timestamp: int = 0
        self._cached_enc_frame: Optional[EncodedImage] = None

        if self._created:
            _GLOBAL_HEADER_PACK(self._buf, 0, 0, 0, _SLOT_IMAGE)

    @property
    def encoding(self) -> EncodingType:
        return self._encoding

    @property
    def jpeg_quality(self) -> int:
        return self._jpeg_quality

    @property
    def webp_quality(self) -> int:
        return self._webp_quality

    def write(self, image: np.ndarray) -> bool:
        if image is None:
            return False

        try:
            if not image.flags.c_contiguous:
                image = _NP_ASCONTIG(image)

            shape = image.shape
            height = shape[0]
            width = shape[1]
            channels = shape[2] if image.ndim == 3 else 1
            enc = self._encoding_id

            if enc == _ENC_RAW:
                payload = memoryview(image).cast("B")
                data_size = payload.nbytes

            elif enc == _ENC_JPEG:
                payload = _JPEG.encode(
                    image,
                    quality=self._jpeg_quality,
                    pixel_format=TJPF_BGR,
                    jpeg_subsample=TJSAMP_420,
                )
                data_size = len(payload)

            elif enc == _ENC_WEBP:
                success, buffer = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, self._webp_quality])
                if not success:
                    return False
                payload = buffer
                data_size = buffer.nbytes

            else:
                logger.error(f"【ImageSlot:{self.name}】 Unsupported encoding.")
                return False

            payload_offset = self._payload_offset
            if payload_offset + IMAGE_HEADER_SIZE + data_size > self._size:
                logger.error(f"【ImageSlot:{self.name}】 Image exceeds shm capacity.")
                return False

            buf = self._buf
            seq = _GLOBAL_HEADER_UNPACK(buf, 0)[0]
            timestamp = _MONOTONIC_NS()

            _GLOBAL_HEADER_PACK(buf, 0, seq + 1, timestamp, _SLOT_IMAGE)
            _IMAGE_HEADER_PACK(buf, payload_offset, height, width, channels, enc, 0, data_size)

            start = payload_offset + IMAGE_HEADER_SIZE
            buf[start : start + data_size] = payload

            _GLOBAL_HEADER_PACK(buf, 0, seq + 2, timestamp, _SLOT_IMAGE)
            return True

        except Exception:
            logger.exception(f"【ImageSlot:{self.name}】 Write failed.")
            return False

    def read(self, *, force: bool = False) -> Optional[np.ndarray]:
        buf = self._buf
        payload_offset = self._payload_offset
        unpack_hdr = _GLOBAL_HEADER_UNPACK
        unpack_img = _IMAGE_HEADER_UNPACK

        while True:
            seq1, timestamp, _ = unpack_hdr(buf, 0)
            if seq1 & 1:
                continue

            if not force and timestamp == self._cached_timestamp and self._cached_image is not None:
                return self._cached_image

            height, width, channels, encoding, _, data_size = unpack_img(buf, payload_offset)

            start = payload_offset + IMAGE_HEADER_SIZE
            payload = buf[start : start + data_size]

            if encoding == _ENC_RAW:
                image = _NP_FROMBUFFER(payload, dtype=_UINT8).reshape(height, width, channels).copy()

            elif encoding == _ENC_JPEG:
                image = _JPEG.decode(bytes(payload))

            elif encoding == _ENC_WEBP:
                image = cv2.imdecode(_NP_FROMBUFFER(payload, dtype=_UINT8), cv2.IMREAD_COLOR)

            else:
                logger.error(f"【ImageSlot:{self.name}】 Unsupported encoding type '{encoding}' during read.")
                return None

            if seq1 != unpack_hdr(buf, 0)[0]:
                continue

            self._cached_timestamp = timestamp
            self._cached_image = image
            return image

    def read_encoded(self, *, force: bool = False) -> Optional[EncodedImage]:
        buf = self._buf
        payload_offset = self._payload_offset
        unpack_hdr = _GLOBAL_HEADER_UNPACK
        unpack_img = _IMAGE_HEADER_UNPACK

        while True:
            seq1, timestamp, _ = unpack_hdr(buf, 0)
            if seq1 & 1:
                continue

            if not force and timestamp == self._cached_enc_timestamp and self._cached_enc_frame is not None:
                return self._cached_enc_frame

            height, width, channels, encoding, _, data_size = unpack_img(buf, payload_offset)

            start = payload_offset + IMAGE_HEADER_SIZE
            data = bytes(buf[start : start + data_size])

            if seq1 != unpack_hdr(buf, 0)[0]:
                continue

            frame = EncodedImage(
                encoding=EncodingType(encoding),
                height=height,
                width=width,
                channels=channels,
                data=data,
                timestamp=timestamp,
            )
            self._cached_enc_timestamp = timestamp
            self._cached_enc_frame = frame
            return frame

    def get_timestamp(self) -> int:
        return _GLOBAL_HEADER_UNPACK(self._buf, 0)[1]

    def close(self, unlink: bool = True) -> None:
        try:
            self._shm.close()
        except Exception:
            pass
        if unlink:
            try:
                self._shm.unlink()
            except Exception:
                pass

    def __enter__(self) -> "ImageSlot":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class SharedMemoryManager:

    __slots__ = (
        "_dds_shm_size",
        "_image_shm_size",
        "_image_jpeg_quality",
        "_image_webp_quality",
        "_dds_slots",
        "_image_slots",
        "_schemas",
    )

    def __init__(
        self,
        *,
        dds_schemas: Optional[Dict[str, Dict[str, Tuple[np.dtype, Tuple[int, ...]]]]] = None,
        image_names: Optional[List[str]] = None,
        image_encodings: Optional[Dict[str, EncodingType]] = None,
        image_jpeg_quality: int = 80,
        image_webp_quality: int = 75,
        dds_shm_size: int = DEFAULT_DDS_SHM_SIZE,
        image_shm_size: int = DEFAULT_IMAGE_SHM_SIZE,
    ) -> None:
        self._dds_shm_size = dds_shm_size
        self._image_shm_size = image_shm_size
        self._image_jpeg_quality = image_jpeg_quality
        self._image_webp_quality = image_webp_quality

        self._dds_slots: Dict[str, DDSSlot] = {}
        self._image_slots: Dict[str, ImageSlot] = {}
        self._schemas: Dict[str, DDSSchema] = {}

        if dds_schemas:
            for name, schema_def in dds_schemas.items():
                self.register_dds(name, schema_def)

        if image_names:
            encodings = image_encodings or {}
            for name in image_names:
                self.register_image(name, encoding=encodings.get(name, EncodingType.RAW))

    def register_dds(
        self,
        name: str,
        schema_definition: Dict[str, Tuple[np.dtype, Tuple[int, ...]]],
    ) -> DDSSlot:
        slot = self._dds_slots.get(name)
        if slot is not None:
            return slot

        schema = DDSSchema(schema_definition)
        slot = DDSSlot(name=name, schema=schema, shm_size=self._dds_shm_size)
        self._schemas[name] = schema
        self._dds_slots[name] = slot
        return slot

    def write_dds(self, name: str, data: Dict[str, np.ndarray]) -> bool:
        slot = self._dds_slots.get(name)
        if slot is None:
            logger.error(f"【SharedMemoryManager】 DDS slot '{name}' not found.")
            return False
        return slot.write(data)

    def read_dds(self, name: str) -> Optional[Dict[str, np.ndarray]]:
        slot = self._dds_slots.get(name)
        if slot is None:
            logger.error(f"【SharedMemoryManager】 DDS slot '{name}' not found.")
            return None
        return slot.read()

    def get_dds_timestamp(self, name: str) -> int:
        slot = self._dds_slots.get(name)
        if slot is None:
            logger.error(f"【SharedMemoryManager】 DDS slot '{name}' not found.")
            return 0
        return slot.get_timestamp()

    def registered_dds(self) -> List[str]:
        return list(self._dds_slots.keys())

    def register_image(
        self,
        name: str,
        encoding: EncodingType = EncodingType.RAW,
        jpeg_quality: int = 80,
        webp_quality: int = 75,
    ) -> ImageSlot:
        slot = self._image_slots.get(name)
        if slot is not None:
            return slot

        slot = ImageSlot(
            name=name,
            shm_size=self._image_shm_size,
            encoding=encoding,
            jpeg_quality=jpeg_quality,
            webp_quality=webp_quality,
        )
        self._image_slots[name] = slot
        return slot

    def write_image(self, image_name: str, image: np.ndarray) -> bool:
        slot = self._image_slots.get(image_name)
        if slot is None:
            logger.error(f"【SharedMemoryManager】 Image slot '{image_name}' not found.")
            return False
        return slot.write(image)

    def read_image(self, image_name: str, *, force: bool = False) -> Optional[np.ndarray]:
        slot = self._image_slots.get(image_name)
        if slot is None:
            logger.error(f"【SharedMemoryManager】 Image slot '{image_name}' not found.")
            return None
        return slot.read(force=force)

    def read_image_encoded(self, image_name: str, *, force: bool = False) -> Optional[EncodedImage]:
        slot = self._image_slots.get(image_name)
        if slot is None:
            logger.error(f"【SharedMemoryManager】 Image slot '{image_name}' not found.")
            return None
        return slot.read_encoded(force=force)

    def get_image_timestamp(self, image_name: str) -> int:
        slot = self._image_slots.get(image_name)
        if slot is None:
            logger.error(f"【SharedMemoryManager】 Image slot '{image_name}' not found.")
            return 0
        return slot.get_timestamp()

    def registered_images(self) -> List[str]:
        return list(self._image_slots.keys())

    def write_dds_batch(self, batch: Dict[str, Dict[str, np.ndarray]]) -> bool:
        slots = self._dds_slots
        success = True
        for name, data in batch.items():
            slot = slots.get(name)
            if slot is None:
                logger.error(f"【SharedMemoryManager】 DDS slot '{name}' not found.")
                success = False
                continue
            if not slot.write(data):
                success = False
        return success

    def read_dds_batch(self, names: Optional[List[str]] = None) -> Dict[str, Dict[str, np.ndarray]]:
        slots = self._dds_slots
        result: Dict[str, Dict[str, np.ndarray]] = {}
        target = names if names is not None else list(slots.keys())
        for name in target:
            slot = slots.get(name)
            if slot is None:
                continue
            data = slot.read()
            if data is not None:
                result[name] = data
        return result

    def write_images(self, images: Dict[str, np.ndarray]) -> bool:
        slots = self._image_slots
        success = True
        for name, image in images.items():
            slot = slots.get(name)
            if slot is None:
                logger.error(f"【SharedMemoryManager】 Image slot '{name}' not found.")
                success = False
                continue
            if not slot.write(image):
                success = False
        return success

    def read_images(self, image_names: Optional[List[str]] = None, *, force: bool = False) -> Dict[str, np.ndarray]:
        slots = self._image_slots
        result: Dict[str, np.ndarray] = {}
        target = image_names if image_names is not None else list(slots.keys())
        for name in target:
            slot = slots.get(name)
            if slot is None:
                continue
            image = slot.read(force=force)
            if image is not None:
                result[name] = image
        return result

    def read_images_encoded(self, image_names: Optional[List[str]] = None, *, force: bool = False) -> Dict[str, EncodedImage]:
        slots = self._image_slots
        result: Dict[str, EncodedImage] = {}
        target = image_names if image_names is not None else list(slots.keys())
        for name in target:
            slot = slots.get(name)
            if slot is None:
                continue
            frame = slot.read_encoded(force=force)
            if frame is not None:
                result[name] = frame
        return result

    def close(self, unlink: bool = False) -> None:
        for slot in self._dds_slots.values():
            slot.close(unlink=unlink)
        self._dds_slots.clear()

        for slot in self._image_slots.values():
            slot.close(unlink=unlink)
        self._image_slots.clear()

    def unlink_all(self) -> None:
        self.close(unlink=True)

    def __enter__(self) -> "SharedMemoryManager":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


isaac_shared_memory = SharedMemoryManager()
