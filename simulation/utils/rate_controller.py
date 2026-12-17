from __future__ import annotations

import time
import heapq
import threading
from loguru import logger
from typing import Callable, Dict, Literal
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

MIN_HZ = 10
MAX_HZ = 500

NS_PER_SEC = 1_000_000_000

TaskType = Literal["pub", "sub"]

_perf_ns = time.perf_counter_ns
_sleep = time.sleep


class TaskStats:

    __slots__ = ("ticks", "overruns", "max_jitter_ns", "avg_period_ns", "_ema_alpha")

    def __init__(self):
        self.ticks = 0
        self.overruns = 0
        self.max_jitter_ns = 0
        self.avg_period_ns = 0
        self._ema_alpha = 0.05

    def record(self, actual_period_ns: int, target_period_ns: int, overrun: bool):
        self.ticks += 1

        if overrun:
            self.overruns += 1

        jitter = abs(actual_period_ns - target_period_ns)

        if jitter > self.max_jitter_ns:
            self.max_jitter_ns = jitter

        if self.avg_period_ns == 0:
            self.avg_period_ns = actual_period_ns
        else:
            a = self._ema_alpha
            self.avg_period_ns = int(self.avg_period_ns * (1 - a) + actual_period_ns * a)

    @property
    def achieved_hz(self):
        if self.avg_period_ns == 0:
            return 0

        return NS_PER_SEC / self.avg_period_ns

    @property
    def max_jitter_ms(self):
        return self.max_jitter_ns / 1e6

    def __repr__(self):
        return f"hz={self.achieved_hz:.2f}, " f"ticks={self.ticks}, " f"overruns={self.overruns}, " f"jitter={self.max_jitter_ms:.3f}ms"


@dataclass(slots=True)
class ScheduledTask:

    name: str

    callback: Callable[[], None]

    period_ns: int

    next_run_ns: int

    task_type: TaskType = "pub"

    enabled: bool = True

    stats: TaskStats = field(default_factory=TaskStats)

    last_run_ns: int = 0

    generation: int = 0

    def update_rate(self, hz: float):
        self.period_ns = int(NS_PER_SEC / hz)
        self.generation += 1


@dataclass(order=True, slots=True)
class HeapEntry:

    next_run_ns: int

    generation: int

    task: ScheduledTask = field(compare=False)


class RateScheduler:

    def __init__(self, pub_worker_count: int = 12, sub_worker_count: int = 4, spin_margin_ns: int = 300_000):
        self._tasks: Dict[str, ScheduledTask] = {}
        self._heap: list[HeapEntry] = []
        self._lock = threading.Lock()
        self._running = False
        self._spin_margin_ns = spin_margin_ns
        self._stop_event = threading.Event()

        self._pub_executor = ThreadPoolExecutor(
            max_workers=pub_worker_count,
            thread_name_prefix="pub_worker",
        )

        self._sub_executor = ThreadPoolExecutor(
            max_workers=sub_worker_count,
            thread_name_prefix="sub_worker",
        )

        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop,
            daemon=True,
            name="scheduler",
        )

    def register(self, name: str, callback: Callable[[], None], hz: float, task_type: TaskType = "pub"):
        if hz <= 0:
            raise ValueError("hz must > 0")

        if not (MIN_HZ <= hz <= MAX_HZ):
            logger.warning(f"【Rate Scheduler】 {name} frequency {hz}Hz outside recommended range [{MIN_HZ}-{MAX_HZ}]Hz")

        period_ns = int(NS_PER_SEC / hz)
        now = _perf_ns()
        task = ScheduledTask(
            name=name,
            callback=callback,
            period_ns=period_ns,
            next_run_ns=now + period_ns,
            task_type=task_type,
        )

        with self._lock:
            if name in self._tasks:
                raise ValueError(f"{name} already exists")
            self._tasks[name] = task
            heapq.heappush(self._heap, HeapEntry(task.next_run_ns, task.generation, task))

        logger.info(f"【Rate Scheduler】 {name} registered @ {hz}Hz (type={task_type})")

    def start(self):
        if self._running:
            return

        self._running = True
        self._stop_event.clear()
        self._scheduler_thread.start()
        logger.info("【Rate Scheduler】 Scheduler started")

    def stop(self):
        self._running = False
        self._stop_event.set()
        if self._scheduler_thread.is_alive():
            self._scheduler_thread.join()
        self._pub_executor.shutdown(wait=True)
        self._sub_executor.shutdown(wait=True)
        logger.info("【Rate Scheduler】 Scheduler stopped")

    def set_rate(self, name: str, hz: float):
        with self._lock:
            task = self._tasks.get(name)
            if task is None:
                return False
            task.update_rate(hz)
            task.next_run_ns = _perf_ns() + task.period_ns
            heapq.heappush(self._heap, HeapEntry(task.next_run_ns, task.generation, task))
        return True

    def enable(self, name: str, enabled: bool):
        task = self._tasks.get(name)
        if task:
            task.enabled = enabled
            return True
        return False

    def _execute_task(self, task: ScheduledTask, scheduled_time_ns: int):
        start_ns = _perf_ns()

        try:
            task.callback()
        except Exception as e:
            logger.exception(f"【Rate Scheduler】 {task.name} callback error: {e}")

        if task.last_run_ns:
            actual_period = start_ns - task.last_run_ns
            overrun = actual_period > task.period_ns
            task.stats.record(actual_period, task.period_ns, overrun)
        task.last_run_ns = start_ns

    def _scheduler_loop(self):
        while not self._stop_event.is_set():
            now = _perf_ns()
            entry = None
            with self._lock:
                if self._heap:
                    entry = self._heap[0]
            if entry is None:
                _sleep(0.001)
                continue

            wait_ns = entry.next_run_ns - now
            if wait_ns > self._spin_margin_ns:
                _sleep((wait_ns - self._spin_margin_ns) / NS_PER_SEC)
                continue

            while _perf_ns() < entry.next_run_ns:
                pass

            with self._lock:
                if not self._heap:
                    continue
                entry = heapq.heappop(self._heap)

            task = entry.task
            if entry.generation != task.generation:
                continue

            if task.enabled:
                executor = self._pub_executor if task.task_type == "pub" else self._sub_executor
                executor.submit(self._execute_task, task, entry.next_run_ns)

            task.next_run_ns += task.period_ns
            heapq.heappush(self._heap, HeapEntry(task.next_run_ns, task.generation, task))

    def stats(self) -> Dict[str, TaskStats]:
        return {name: task.stats for name, task in self._tasks.items()}

    def print_stats(self):
        pub_tasks = {n: t for n, t in self._tasks.items() if t.task_type == "pub"}
        sub_tasks = {n: t for n, t in self._tasks.items() if t.task_type == "sub"}

        if pub_tasks:
            logger.info("【Rate Scheduler】 ── Publisher tasks ──")
            for name, task in pub_tasks.items():
                logger.info(f"【Rate Scheduler】   {name} => {task.stats}")

        if sub_tasks:
            logger.info("【Rate Scheduler】 ── Subscriber consumer tasks ──")
            for name, task in sub_tasks.items():
                logger.info(f"【Rate Scheduler】   {name} => {task.stats}")


isaac_rate_controller = RateScheduler(pub_worker_count=6, sub_worker_count=6, spin_margin_ns=300_000)
