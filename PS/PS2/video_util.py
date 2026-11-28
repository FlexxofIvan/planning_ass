from typing import List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
from environment import ManipulatorEnv, State
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas


def animate_plan(env: ManipulatorEnv, plan: List[State], video_output_file: Optional[str] = "solve_4R.mp4"):
    """
    Visualizes the plan with pyplot and, optionally, saves it to the video file.

    :param env: Manipulator environment
    :param plan: Plan - sequence of states
    :param video_output_file: If not None, saves animation to this file. Suggested extension is .mp4.
    """
    video_writer = None
    fig, ax = plt.subplots()
    canvas = FigureCanvas(fig) if video_output_file is not None else None
    try:
        for state in plan:
            ax.clear()
            plt.sca(ax)
            env.state = state
            env.render(plt_show=False)
            ax.set(xlim=(-4.5, 4.5), ylim=(-4.5, 4.5))
            ax.set_aspect("equal", adjustable="box")

            if canvas is None:
                plt.pause(0.05)
                continue

            canvas.draw()
            frame = cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
            if video_writer is None:
                height, width = frame.shape[:2]
                video_writer = cv2.VideoWriter(
                    video_output_file, cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height)
                )
                if not video_writer.isOpened():
                    raise RuntimeError(f"Could not open video output: {video_output_file}")
            video_writer.write(frame)

        if canvas is None:
            plt.show()
    finally:
        if video_writer is not None:
            video_writer.release()
        plt.close(fig)
