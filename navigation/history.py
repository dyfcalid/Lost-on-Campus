import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io
import base64
from typing import List, Dict, Any, Optional, Union, Callable, Tuple
from dataclasses import dataclass, field

@dataclass
class HistoryStep:
    """
    Represents a single step in the agent's history.
    """
    step_idx: int
    observation: Dict[str, Any]  # Raw observations (images, depth, scores, etc.)
    action: str                  # The action taken
    response_text: str           # The raw text response from the VLM
    model_input: Optional[Any] = None # The formatted prompt/message sent to VLM for this step
    position: Optional[np.ndarray] = None
    rotation: Optional[np.ndarray] = None
    similarity: float = 0.0
    collision_risk: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

class HistoryManager:
    """
    Manages structured history for navigation, tracking trajectory patterns,
    similarity trends, and behavioral loops.
    """
    def __init__(self, max_length=100, sliding_window=5, grid_length=8, loop_detection_window=5):
        self.max_length = max_length
        self.sliding_window = sliding_window
        self.grid_length = grid_length
        self.loop_detection_window = loop_detection_window
        self.steps: List[HistoryStep] = []
        
        # Computed metrics (from StructuredHistory)
        self.distances_moved = []  # Distance moved per step
        self.similarity_deltas = []  # Change in similarity per step
    
    def add_step(self, step: HistoryStep):
        """Add a fully formed HistoryStep object."""
        self.steps.append(step)
        
        # Compute metrics
        # Distance
        dist = 0.0
        if step.position is not None:
            # Find last valid position
            prev_position = None
            for s in reversed(self.steps[:-1]):
                if s.position is not None:
                    prev_position = s.position
                    break
            
            if prev_position is not None:
                dist = np.linalg.norm(step.position - prev_position)
        
        self.distances_moved.append(dist)
            
        # Similarity Delta
        if len(self.steps) > 1:
            delta = self.steps[-1].similarity - self.steps[-2].similarity
            self.similarity_deltas.append(delta)
        else:
            self.similarity_deltas.append(0.0)

    def create_and_add_step(self, 
                           step_idx: int, 
                           observation: Dict[str, Any], 
                           action: str, 
                           response_text: str,
                           model_input: Optional[Any] = None,
                           position: Optional[np.ndarray] = None, 
                           rotation: Optional[np.ndarray] = None, 
                           similarity: float = 0.0, 
                           collision_risk: bool = False,
                           **kwargs):
        """Helper to create and add a step in one go."""
        step = HistoryStep(
            step_idx=step_idx,
            observation=observation,
            action=action,
            response_text=response_text,
            model_input=model_input,
            position=position,
            rotation=rotation,
            similarity=similarity,
            collision_risk=collision_risk,
            metadata=kwargs
        )
        self.add_step(step)

    def get_last_step(self) -> Optional[HistoryStep]:
        return self.steps[-1] if self.steps else None

    def __len__(self) -> int:
        return len(self.steps)
    
    @property
    def step_indices(self) -> List[int]:
        """Returns a list of all step indices in the history."""
        return [step.step_idx for step in self.steps]

    @property
    def actions(self) -> List[str]:
        """Returns a list of all actions in the history."""
        return [step.action for step in self.steps]

    @property
    def positions(self) -> List[np.ndarray]:
        """Returns a list of all positions in the history."""
        return [step.position for step in self.steps if step.position is not None]

    @property
    def observations(self) -> List[Dict[str, Any]]:
        """Returns a list of all raw observations in the history."""
        return [step.observation for step in self.steps]

    @property
    def similarities(self) -> List[float]:
        """Returns a list of all similarity scores in the history."""
        return [step.similarity for step in self.steps]

    @property
    def dialogue_history(self) -> List[Tuple[Any, str]]:
        """
        Returns a list of all dialogue turns as (model_input, response_text) tuples.
        Represents the history of User Input (Formatted Prompt) -> Assistant Output.
        """
        return [(step.model_input, step.response_text) for step in self.steps]

    def get_history(self, 
                   mode: str = 'full', 
                   window_size: Optional[int] = None, 
                   formatter: Optional[Callable[[List[HistoryStep]], Any]] = None) -> Any:
        """
        Retrieve history based on mode and optional formatting.
        Args:
            mode: 'full' (all steps) or 'sliding_window' (last N steps).
            window_size: Size of the window if mode is 'sliding_window'.
            formatter: A function that takes a list of HistoryStep and returns the desired format.
        """
        if mode == 'sliding_window':
            window_size = window_size or self.sliding_window
            target_steps = self.steps[-window_size:]
        elif mode == 'grid':
            target_steps = self.steps[-self.grid_length:]
        else:
            target_steps = self.steps

        if formatter:
            return formatter(target_steps)
        return target_steps

    def _annotate_image(self, 
                       image: Image.Image,
                       step_idx: int, 
                       action: str, 
                       similarity: float, 
                       is_current: Optional[bool] = False) -> Image.Image:
        """Add text annotations to an image."""
        # Resize to consistent size
        target_size = (256, 256)
        img = image.copy().resize(target_size, Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(img)
        
        # Try to load a font, fall back to default
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
            font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except:
            font = ImageFont.load_default()
            font_small = font
        
        # Background rectangle for text
        rect_height = 50
        draw.rectangle([(0, 0), (target_size[0], rect_height)], fill=(0, 0, 0, 180))
        # draw.rectangle([(0, 0), (target_size[0], rect_height)], fill=(255, 255, 255, 180))
        
        # Step and action text
        step_text = f"Step {step_idx}"
        if is_current:
            step_text += " (NOW)"
        draw.text((5, 2), step_text, fill=(255, 255, 0), font=font)
        
        # Action with arrow indicator
        action_symbols = {
            'W': '↑ Forward',
            'S': '↓ Backward', 
            'A': '↰ Left 45°',
            'D': '↱ Right 45°',
            'Q': '↶ Left 15°',
            'E': '↷ Right 15°',
            'X': '⊗ Stop',
            '': '○ Start',
            'TBD': 'TBD'
        }
        action_text = f"Act: {action_symbols.get(action, action)}"
        draw.text((5, 22), action_text, fill=(0, 255, 0), font=font_small)
        
        # Similarity score with color coding
        if similarity is not None:
            sim_color = (0, 255, 0) if similarity > 0.6 else (255, 255, 0) if similarity > 0.3 else (255, 100, 100)
            sim_text = f"Sim: {similarity:.3f}"
            draw.text((5, 36), sim_text, fill=sim_color, font=font_small)
        
        # Border for current frame
        if is_current:
            for i in range(3):
                draw.rectangle([(i, i), (target_size[0]-1-i, target_size[1]-1-i)], outline=(0, 255, 255))
        
        return img
    
    def create_history_grid(self, 
                           current_image=None, 
                           current_step=None, 
                           current_similarity=None, 
                           goal_image=None, 
                           cols=3,
                           show_similarity=True) -> Image.Image:
        """
        Create a grid image showing navigation history with temporal annotations.
        
        Args:
            current_image: Current front view (PIL Image)
            current_step: Current step number
            current_similarity: Current similarity score
            goal_image: Goal image to include (PIL Image)
            cols: Number of columns in grid
            show_similarity: Whether to show similarity annotations on history grid
        
        Returns:
            PIL.Image: Annotated grid image
        """
        images_to_show = []
        
        # Get recent steps with valid front_image (last grid_length)
        steps_with_images = [
            s for s in self.steps 
            if s.observation.get('img_front') is not None
        ][-self.grid_length:]
        
        # Add historical images
        for step in steps_with_images:
            front_img = step.observation['img_front']
            if not isinstance(front_img, Image.Image):
                front_img = Image.fromarray(front_img)
            annotated = self._annotate_image(
                front_img,
                step.step_idx,
                step.action,
                step.similarity if show_similarity else None,
                is_current=False,
            )
            images_to_show.append(annotated)
        
        # Add current image
        if current_image is not None:
            # current_action = self.actions[-1] if self.actions else ''
            current_action = 'TBD'
            annotated_current = self._annotate_image(
                current_image,
                current_step,
                current_action,
                current_similarity if show_similarity else None,
                is_current=True
            )
            images_to_show.append(annotated_current)
        
        if not images_to_show:
            # Return empty image if no history
            return Image.new('RGB', (256, 256), (128, 128, 128))
        
        # Calculate grid dimensions
        n_images = len(images_to_show)
        rows = (n_images + cols - 1) // cols
        
        cell_size = 256
        grid_width = cols * cell_size
        grid_height = rows * cell_size
        
        # # Add space for goal image on the right
        # if goal_image is not None:
        #     grid_width += cell_size + 10  # Extra space for separator
        
        # Create grid
        # grid = Image.new('RGB', (grid_width, grid_height), (40, 40, 40))
        grid = Image.new('RGB', (grid_width, grid_height), (0, 0, 0))
        draw = ImageDraw.Draw(grid)
        
        # Paste history images
        for i, img in enumerate(images_to_show):
            row = i // cols
            col = i % cols
            x = col * cell_size
            y = row * cell_size
            grid.paste(img, (x, y))
            
            # Draw connection arrows between sequential images
            if i > 0 and col > 0:
                # Arrow from previous to current
                arrow_start_x = (col - 1) * cell_size + cell_size - 10
                arrow_end_x = col * cell_size + 10
                arrow_y = y + cell_size // 2
                draw.line([(arrow_start_x, arrow_y), (arrow_end_x, arrow_y)], fill=(100, 100, 100), width=2)
        
        # # Add goal image with label
        # if goal_image is not None:
        #     goal_x = cols * cell_size + 10
        #     goal_resized = goal_image.resize((cell_size, cell_size), Image.Resampling.LANCZOS)
            
        #     # Add label above goal
        #     try:
        #         font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        #     except:
        #         font = ImageFont.load_default()
            
        #     # Center goal vertically
        #     goal_y = (grid_height - cell_size) // 2
        #     grid.paste(goal_resized, (goal_x, goal_y))
            
        #     # Draw "GOAL" label
        #     draw.rectangle([(goal_x, goal_y), (goal_x + cell_size, goal_y + 30)], fill=(0, 100, 0))
        #     draw.text((goal_x + 90, goal_y + 5), "GOAL", fill=(255, 255, 255), font=font)
            
        #     # Draw border around goal
        #     for i in range(3):
        #         draw.rectangle(
        #             [(goal_x - i, goal_y - i), (goal_x + cell_size + i, goal_y + cell_size + i)],
        #             outline=(0, 255, 0)
        #         )
        
        return grid
    
    def get_history_grid_base64(self, current_image=None, current_step=None, 
                                 current_similarity=None, goal_image=None, cols=3,
                                 show_similarity=True):
        """Get history grid as base64 encoded string."""
        grid = self.create_history_grid(
            current_image=current_image,
            current_step=current_step,
            current_similarity=current_similarity,
            goal_image=goal_image,
            cols=cols,
            show_similarity=show_similarity,
        )
        # grid.save(f'history_grid_{current_step:04d}.jpg')
        buffered = io.BytesIO()
        grid.save(buffered, format="JPEG", quality=90)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    def get_similarity_trend(self, window=5) -> str:
        """Analyze recent similarity trend."""
        similarities = [s.similarity for s in self.steps]
        if len(similarities) < 2:
            return "insufficient_data"
        
        recent_sims = similarities[-window:]
        
        if len(recent_sims) < 2:
            return "stable"
        
        # Linear regression slope
        x = np.arange(len(recent_sims))
        slope = np.polyfit(x, recent_sims, 1)[0]
        
        if slope > 0.01:
            return "improving"
        elif slope < -0.01:
            return "declining"
        else:
            return "stable"
    
    def detect_oscillation(self, window=None, min_oscillations=2):
        """
        Detect oscillating behavior (e.g., A-D-A-D or Q-E-Q-E).
        Only detects if the MOST RECENT actions form a continuous oscillation pattern.
        
        Args:
            window: Maximum number of recent actions to check
            min_oscillations: Minimum number of consecutive opposite pairs to consider as oscillation
        
        Returns:
            bool: True if recent actions show continuous oscillation pattern
        """
        if window is None:
            window = self.loop_detection_window
            
        actions = self.actions
        if len(actions) < 2 * min_oscillations:  # Need at least 2 oscillations (4 actions)
            return False
        
        recent_actions = actions[-window:]
        
        # Check for alternating patterns
        opposite_pairs = [('A', 'D'), ('D', 'A'), ('Q', 'E'), ('E', 'Q'), ('W', 'S'), ('S', 'W')]
        
        # Count CONTINUOUS oscillations from the END
        continuous_oscillation_count = 0
        for i in range(len(recent_actions) - 1, 0, -1):  # Iterate backwards
            pair = (recent_actions[i-1], recent_actions[i])
            if pair in opposite_pairs:
                continuous_oscillation_count += 1
            else:
                # Break as soon as we find a non-oscillating pair
                break
        
        # Return True if we have at least min_oscillations consecutive opposite pairs
        return continuous_oscillation_count >= min_oscillations
    
    def detect_position_loop(self, threshold=2.0):
        """Detect if agent is revisiting similar positions."""
        positions = self.positions
        if len(positions) < 4:
            return False
        
        current_pos = positions[-1]
        
        # Check if current position is close to any recent position (excluding immediate previous)
        for i in range(max(0, len(positions) - 10), len(positions) - 2):
            dist = np.linalg.norm(current_pos - positions[i])
            if dist < threshold:
                return True
        
        return False
    
    def get_recent_collision_count(self, window=5):
        """Count collisions in recent history."""
        # Assuming collision_risk is stored as boolean or int
        risks = [s.collision_risk for s in self.steps]
        if not risks:
            return 0
        return sum(risks[-window:])
    
    def compute_progress_score(self):
        """
        Compute an overall progress score based on:
        - Similarity improvement
        - Distance efficiency
        - Collision avoidance
        """
        similarities = [s.similarity for s in self.steps]
        if len(similarities) < 2:
            return 0.0
        
        # Similarity improvement (0-40 points)
        sim_change = similarities[-1] - similarities[0]
        sim_score = max(0, min(40, sim_change * 100))
        
        # Efficiency: positive movement, penalize backtracking (0-30 points)
        total_distance = sum(self.distances_moved)
        positions = self.positions
        if total_distance > 0 and len(positions) > 1:
            straight_dist = np.linalg.norm(positions[-1] - positions[0])
            efficiency = straight_dist / (total_distance + 1e-6)
            efficiency_score = efficiency * 30
        else:
            efficiency_score = 0
        
        # Collision avoidance (0-30 points)
        collision_risks = [s.collision_risk for s in self.steps]
        collision_penalty = sum(collision_risks) * 5
        collision_score = max(0, 30 - collision_penalty)
        
        return sim_score + efficiency_score + collision_score
    
    def get_summary_text(self):
        """Generate a human-readable summary for VLM prompt."""
        if not self.steps:
            return "No history yet."
        
        summary_parts = []
        
        # Basic stats
        summary_parts.append(f"Steps taken: {len(self.steps)}")
        summary_parts.append(f"Current similarity: {self.steps[-1].similarity:.3f}")
        
        # Trend analysis
        trend = self.get_similarity_trend()
        summary_parts.append(f"Similarity trend: {trend}")
        
        # Recent actions
        recent_actions_str = " -> ".join(self.actions[-5:])
        summary_parts.append(f"Recent actions: {recent_actions_str}")
        
        # Warning flags
        if self.detect_oscillation():
            summary_parts.append("WARNING: Oscillating behavior detected!")
        
        if self.detect_position_loop():
            summary_parts.append("WARNING: Revisiting previous locations!")
        
        collision_count = self.get_recent_collision_count()
        if collision_count > 0:
            summary_parts.append(f"Recent collisions: {collision_count}")
        
        # Progress score
        progress = self.compute_progress_score()
        summary_parts.append(f"Progress score: {progress:.1f}/100")
        
        return "\n".join(summary_parts)
    
    def get_trajectory_stats(self) -> Dict[str, Any]:
        """Return detailed statistics as a dictionary."""
        if not self.steps:
            return {}
        similarities = [s.similarity for s in self.steps]
        return {
            'total_steps': int(len(self.steps)),
            'current_similarity': float(similarities[-1]),
            'max_similarity': float(max(similarities)),
            'similarity_trend': self.get_similarity_trend(),
            'has_oscillation': bool(self.detect_oscillation()),
            'has_position_loop': bool(self.detect_position_loop()),
            'recent_collision_count': int(self.get_recent_collision_count()),
            'progress_score': float(self.compute_progress_score()),
            'total_distance': float(sum(self.distances_moved)),
            'action_counts': {action: self.actions.count(action) for action in set(self.actions)}
        }
    
    def get_action_sequence_text(self):
        """Get formatted action sequence for analysis."""
        if not self.actions:
            return "No actions yet."
        
        action_details = []
        for i, (action, sim) in enumerate(zip(self.actions, self.similarities)):
            delta = ""
            if i > 0:
                d = sim - self.similarities[i-1]
                delta = f" (Δ{d:+.3f})"
            action_details.append(f"Step{i+1}: {action}{delta}")
        
        return " → ".join(action_details[-10:])  # Last 10 steps