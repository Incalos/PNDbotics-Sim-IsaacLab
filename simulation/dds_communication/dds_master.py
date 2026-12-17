from __future__ import annotations

from loguru import logger
from .dds_base import DDSObject
from typing import Dict, Optional
from utils.rate_controller import isaac_rate_controller


class DDSManager:
    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        self.objects: Dict[str, DDSObject] = {}
        self.dds_manager_initialized = False
        self.scheduler = isaac_rate_controller
        self._init_dds()

    def _init_dds(self) -> bool:
        if self.dds_manager_initialized:
            return True
        try:
            self.dds_manager_initialized = True
            logger.info("【DDS Manager】 DDS manager initialized successfully")
            return True
        except Exception as e:
            logger.error(f"【DDS Manager】 DDS manager initialization failed: {e}")
            return False

    def register_object(self, name: str, obj: DDSObject) -> bool:
        if name in self.objects:
            logger.error(f"【DDS Manager】 Object '{name}' already exists")
            return False
        try:
            self.objects[name] = obj
            publish_hz = obj.dds_hz
            if hasattr(obj, "setup_subscriber") and callable(obj.setup_subscriber):
                if obj.setup_subscriber():
                    logger.info(f"【DDS Manager】 '{name}' subscriber ready")
                else:
                    logger.warning(f"【DDS Manager】 '{name}' subscriber setup failed")

            if hasattr(obj, "setup_publisher") and callable(obj.setup_publisher):
                if obj.setup_publisher():
                    self.scheduler.register(
                        name=f"dds_pub_{name}",
                        callback=obj.dds_publisher,
                        hz=publish_hz,
                        task_type="pub",
                    )
                    logger.info(f"【DDS Manager】 '{name}' publisher registered @ {publish_hz}Hz via scheduler (type=pub)")
                else:
                    logger.warning(f"【DDS Manager】 '{name}' publisher setup failed")

            logger.info(f"【DDS Manager】 Register object '{name}' success")
            return True
        except Exception as e:
            logger.error(f"【DDS Manager】 Register object '{name}' failed: {e}")
            return False

    def unregister_object(self, name: str) -> bool:
        if name not in self.objects:
            logger.error(f"【DDS Manager】 Object '{name}' not found")
            return False

        obj = self.objects[name]
        obj.stop_communication()

        self.scheduler.enable(f"dds_pub_{name}", enabled=False)

        del self.objects[name]
        logger.info(f"【DDS Manager】 Unregister object '{name}' success")
        return True

    def get_object(self, name: str) -> Optional[DDSObject]:
        if name not in self.objects:
            logger.error(f"【DDS Manager】 Object '{name}' not found, objects: {list(self.objects.keys())}")
        else:
            return self.objects[name]

    def stop_all_communication(self):
        for obj in self.objects.values():
            obj.stop_communication()
        logger.info("【DDS Manager】 All communication stopped")


isaac_dds_manager = DDSManager()
