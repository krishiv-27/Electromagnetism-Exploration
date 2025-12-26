"""
Computational Electromagnetism Simulator
AP Physics C: Electricity & Magnetism Alignment
Author: Krishiv
Version: 1.0
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from typing import Tuple, List, Optional
import time

# Physical Constants (SI units)
EPSILON_0 = 8.854187817e-12  # Vacuum permittivity [F/m]
MU_0 = 4 * np.pi * 1e-7  # Vacuum permeability [N/A^2]
K_E = 1 / (4 * np.pi * EPSILON_0)  # Coulomb's constant [N·m²/C²]
K_M = MU_0 / (4 * np.pi)  # Biot-Savart constant [T·m/A]

class ElectricFieldSimulator:
    """Simulator for electric fields using Coulomb's Law"""
    
    @staticmethod
    def point_charge_field(q: float, position: np.ndarray, 
                          grid_x: np.ndarray, grid_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate electric field from a point charge.
        
        Parameters:
        -----------
        q : float
            Charge in Coulombs (can be positive or negative)
        position : np.ndarray (2,)
            [x, y] position of charge in meters
        grid_x, grid_y : np.ndarray
            2D meshgrid arrays for evaluation points
            
        Returns:
        --------
        Ex, Ey : np.ndarray
            Electric field components in x and y directions [V/m]
        """
        # Create position vectors for all grid points
        # Broadcasting to handle 2D grid efficiently
        dx = grid_x - position[0]
        dy = grid_y - position[1]
        
        # Distance from charge to each grid point
        r = np.sqrt(dx**2 + dy**2)
        
        # Avoid division by zero at charge location
        r = np.where(r < 1e-10, np.inf, r)
        
        # Coulomb's Law: E = k * q / r^2 * r_hat
        # r_hat = [dx/r, dy/r]
        magnitude = K_E * q / (r**2)
        
        # Field components
        Ex = magnitude * dx / r
        Ey = magnitude * dy / r
        
        return Ex, Ey
    
    @staticmethod
    def multiple_charges_field(charges: List[Tuple[float, np.ndarray]], 
                              grid_x: np.ndarray, grid_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate electric field from multiple point charges using superposition.
        
        Parameters:
        -----------
        charges : list of tuples
            Each tuple: (charge_value, [x, y] position)
        grid_x, grid_y : np.ndarray
            2D meshgrid arrays
            
        Returns:
        --------
        Ex_total, Ey_total : np.ndarray
            Total electric field components
        """
        # Initialize field arrays
        Ex_total = np.zeros_like(grid_x)
        Ey_total = np.zeros_like(grid_y)
        
        # Superposition: sum fields from all charges
        for q, pos in charges:
            Ex_i, Ey_i = ElectricFieldSimulator.point_charge_field(q, pos, grid_x, grid_y)
            Ex_total += Ex_i
            Ey_total += Ey_i
            
        return Ex_total, Ey_total
    
    @staticmethod
    def dipole_field(q: float, d: float, 
                    grid_x: np.ndarray, grid_y: np.ndarray,
                    orientation: str = 'horizontal') -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate electric field from an electric dipole.
        
        Parameters:
        -----------
        q : float
            Magnitude of each charge (positive value, sign handled internally)
        d : float
            Separation distance between charges [m]
        grid_x, grid_y : np.ndarray
            2D meshgrid arrays
        orientation : str
            'horizontal' or 'vertical' dipole orientation
            
        Returns:
        --------
        Ex, Ey : np.ndarray
            Electric field components
        """
        if orientation == 'horizontal':
            # +q at (-d/2, 0), -q at (d/2, 0)
            charges = [
                (q, np.array([-d/2, 0])),
                (-q, np.array([d/2, 0]))
            ]
        else:  # vertical
            # +q at (0, d/2), -q at (0, -d/2)
            charges = [
                (q, np.array([0, d/2])),
                (-q, np.array([0, -d/2]))
            ]
            
        return ElectricFieldSimulator.multiple_charges_field(charges, grid_x, grid_y)

class MagneticFieldSimulator:
    """Simulator for magnetic fields using Biot-Savart Law"""
    
    @staticmethod
    def straight_wire_field(I: float, wire_length: float, 
                           grid_x: np.ndarray, grid_y: np.ndarray,
                           wire_position: np.ndarray = np.array([0, 0]),
                           wire_orientation: str = 'vertical') -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate magnetic field from a finite straight current-carrying wire.
        
        Parameters:
        -----------
        I : float
            Current in Amperes
        wire_length : float
            Length of wire segment [m]
        grid_x, grid_y : np.ndarray
            2D meshgrid arrays
        wire_position : np.ndarray
            [x, y] position of wire center
        wire_orientation : str
            'vertical' or 'horizontal' wire orientation
            
        Returns:
        --------
        Bx, By : np.ndarray
            Magnetic field components [Tesla]
        """
        # Discretize the wire into small segments
        num_segments = 100
        if wire_orientation == 'vertical':
            # Wire along y-axis
            segment_positions = np.linspace(-wire_length/2, wire_length/2, num_segments)
            dl_vectors = np.array([0, wire_length/num_segments])  # Small segment vector
        else:  # horizontal
            # Wire along x-axis
            segment_positions = np.linspace(-wire_length/2, wire_length/2, num_segments)
            dl_vectors = np.array([wire_length/num_segments, 0])
        
        # Initialize field arrays
        Bx_total = np.zeros_like(grid_x)
        By_total = np.zeros_like(grid_y)
        
        # Biot-Savart Law for each segment
        for pos in segment_positions:
            if wire_orientation == 'vertical':
                segment_center = wire_position + np.array([0, pos])
                dl = dl_vectors
            else:
                segment_center = wire_position + np.array([pos, 0])
                dl = dl_vectors
            
            # Vector from segment to each grid point
            dx = grid_x - segment_center[0]
            dy = grid_y - segment_center[1]
            
            # Distance and unit vector
            r = np.sqrt(dx**2 + dy**2)
            r = np.where(r < 1e-10, np.inf, r)  # Avoid division by zero
            
            # Biot-Savart: dB = (μ₀/4π) * (I dl × r̂) / r²
            # For 2D: dl × r̂ = dl_x * r_y - dl_y * r_x (z-component only)
            cross_product = dl[0] * dy/r - dl[1] * dx/r
            
            # Magnetic field magnitude (out of plane, z-direction)
            # We'll represent this as a scalar field for visualization
            dB_magnitude = K_M * I * cross_product / (r**2)
            
            # For 2D visualization, we show field lines as contours of this scalar
            # In 3D, this would be a vector pointing out of the plane
            Bx_total += dB_magnitude * (-dy/r)  # Approximate in-plane representation
            By_total += dB_magnitude * (dx/r)
        
        return Bx_total, By_total
    
    @staticmethod
    def circular_loop_field(I: float, radius: float,
                           grid_x: np.ndarray, grid_y: np.ndarray,
                           loop_center: np.ndarray = np.array([0, 0])) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate magnetic field from a circular current loop in xy-plane.
        
        Parameters:
        -----------
        I : float
            Current in Amperes
        radius : float
            Loop radius [m]
        grid_x, grid_y : np.ndarray
            2D meshgrid arrays
        loop_center : np.ndarray
            [x, y] center of loop
            
        Returns:
        --------
        Bx, By : np.ndarray
            Magnetic field components [Tesla]
        """
        # Discretize the loop into small segments
        num_segments = 200
        angles = np.linspace(0, 2*np.pi, num_segments, endpoint=False)
        
        # Segment positions and dl vectors
        segment_positions = np.column_stack([
            radius * np.cos(angles),
            radius * np.sin(angles)
        ]) + loop_center
        
        # dl vectors (tangential to circle)
        dl_vectors = np.column_stack([
            -radius * np.sin(angles) * (2*np.pi/num_segments),
            radius * np.cos(angles) * (2*np.pi/num_segments)
        ])
        
        # Initialize field arrays
        Bx_total = np.zeros_like(grid_x)
        By_total = np.zeros_like(grid_y)
        
        # Apply Biot-Savart to each segment
        for i in range(num_segments):
            segment_pos = segment_positions[i]
            dl = dl_vectors[i]
            
            # Vector from segment to each grid point
            dx = grid_x - segment_pos[0]
            dy = grid_y - segment_pos[1]
            dz = 0  # All points in xy-plane
            
            # Distance
            r = np.sqrt(dx**2 + dy**2 + dz**2)
            r = np.where(r < 1e-10, np.inf, r)
            
            # Unit vector
            r_hat_x = dx / r
            r_hat_y = dy / r
            r_hat_z = dz / r
            
            # Cross product: dl × r_hat
            cross_x = dl[1] * r_hat_z - 0 * r_hat_y  # dl_z = 0
            cross_y = 0 * r_hat_x - dl[0] * r_hat_z   # dl_z = 0
            cross_z = dl[0] * r_hat_y - dl[1] * r_hat_x
            
            # Biot-Savart Law
            dB_factor = K_M * I / (r**2)
            
            # Field components (only x and y for 2D visualization)
            Bx_total += dB_factor * cross_x
            By_total += dB_factor * cross_y
        
        return Bx_total, By_total

class VisualizationEngine:
    """Handles all visualization tasks"""
    
    @staticmethod
    def plot_vector_field(grid_x: np.ndarray, grid_y: np.ndarray,
                         field_x: np.ndarray, field_y: np.ndarray,
                         title: str, field_type: str = 'electric',
                         charges: Optional[List[Tuple[float, np.ndarray]]] = None,
                         current_elements: Optional[List] = None,
                         streamlines: bool = True,
                         normalization_factor: float = None):
        """
        Create a comprehensive vector field visualization.
        
        Parameters:
        -----------
        grid_x, grid_y : np.ndarray
            Meshgrid coordinates
        field_x, field_y : np.ndarray
            Field components
        title : str
            Plot title
        field_type : str
            'electric' or 'magnetic'
        charges : list, optional
            For plotting charge locations
        current_elements : list, optional
            For plotting current-carrying elements
        streamlines : bool
            Whether to plot field lines
        normalization_factor : float, optional
            Factor to normalize arrow lengths
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle(f'{title}\n{field_type.capitalize()} Field Visualization', 
                    fontsize=16, fontweight='bold')
        
        # Calculate field magnitude for contour plots
        field_magnitude = np.sqrt(field_x**2 + field_y**2)
        
        # 1. Vector Field Plot
        ax = axes[0, 0]
        # Subsample for clear arrow display
        step = max(1, grid_x.shape[0] // 15)
        
        if normalization_factor is None:
            # Auto-normalize based on field strength
            max_magnitude = np.max(field_magnitude)
            if max_magnitude > 0:
                normalization_factor = 0.2 * np.max([np.abs(grid_x).max(), 
                                                    np.abs(grid_y).max()]) / max_magnitude
            else:
                normalization_factor = 1.0
        
        ax.quiver(grid_x[::step, ::step], grid_y[::step, ::step],
                 field_x[::step, ::step], field_y[::step, ::step],
                 color='red', alpha=0.7, scale=1/normalization_factor,
                 width=0.003, headwidth=3, headlength=4)
        
        # Plot sources
        if charges:
            for q, pos in charges:
                color = 'red' if q > 0 else 'blue'
                marker = '+' if q > 0 else '_'
                ax.plot(pos[0], pos[1], marker=marker, color=color, 
                       markersize=10, markeredgewidth=2)
                # Add charge value
                ax.text(pos[0], pos[1], f'{q:.1e}C', fontsize=8,
                       ha='center', va='bottom' if q > 0 else 'top')
        
        if current_elements:
            for element in current_elements:
                if element['type'] == 'wire':
                    if element['orientation'] == 'vertical':
                        y_range = [-element['length']/2, element['length']/2]
                        ax.plot([element['position'][0]]*2, y_range, 
                               'k-', linewidth=3, alpha=0.7)
                        # Current direction indicator
                        ax.arrow(element['position'][0], -element['length']/4,
                                0, element['length']/8, color='blue',
                                head_width=0.1, head_length=0.2)
                    else:  # horizontal
                        x_range = [-element['length']/2, element['length']/2]
                        ax.plot(x_range, [element['position'][1]]*2,
                               'k-', linewidth=3, alpha=0.7)
                
                elif element['type'] == 'loop':
                    circle = Circle(element['center'], element['radius'],
                                   fill=False, edgecolor='blue', linewidth=2)
                    ax.add_patch(circle)
                    # Current direction indicator
                    angle = np.pi/4
                    ax.arrow(element['center'][0] + element['radius']*np.cos(angle),
                            element['center'][1] + element['radius']*np.sin(angle),
                            -element['radius']*np.sin(angle)*0.3,
                            element['radius']*np.cos(angle)*0.3,
                            color='blue', head_width=0.1, head_length=0.2)
        
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_title('Vector Field with Sources')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax.axvline(x=0, color='k', linestyle='-', alpha=0.3)
        
        # 2. Streamlines (Field Lines)
        ax = axes[0, 1]
        if streamlines and np.max(field_magnitude) > 0:
            # Normalize for streamline visualization
            norm_field_x = field_x / (field_magnitude + 1e-10)
            norm_field_y = field_y / (field_magnitude + 1e-10)
            
            # Create starting points for streamlines
            if charges:
                # Start near charges
                start_points = []
                for q, pos in charges:
                    for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
                        start_points.append([
                            pos[0] + 0.1*np.cos(angle),
                            pos[1] + 0.1*np.sin(angle)
                        ])
                start_points = np.array(start_points)
            else:
                # Uniform starting grid
                x_min, x_max = grid_x.min(), grid_x.max()
                y_min, y_max = grid_y.min(), grid_y.max()
                start_x = np.linspace(x_min*0.8, x_max*0.8, 10)
                start_y = np.linspace(y_min*0.8, y_max*0.8, 10)
                start_x, start_y = np.meshgrid(start_x, start_y)
                start_points = np.column_stack([start_x.ravel(), start_y.ravel()])
            
            ax.streamplot(grid_x, grid_y, norm_field_x, norm_field_y,
                         density=2, linewidth=1, arrowsize=1,
                         color='blue', start_points=start_points)
        
        # Replot sources
        if charges:
            for q, pos in charges:
                color = 'red' if q > 0 else 'blue'
                marker = '+' if q > 0 else '_'
                ax.plot(pos[0], pos[1], marker=marker, color=color,
                       markersize=10, markeredgewidth=2)
        
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_title('Field Lines (Streamlines)')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        # 3. Field Magnitude Contour
        ax = axes[1, 0]
        if np.max(field_magnitude) > 0:
            # Use log scale for better visualization
            log_magnitude = np.log10(field_magnitude + 1e-30)
            contour = ax.contourf(grid_x, grid_y, log_magnitude, 
                                 levels=20, cmap='viridis')
            plt.colorbar(contour, ax=ax, label='log10(Field Magnitude)')
            
            # Add contour lines
            ax.contour(grid_x, grid_y, log_magnitude, 
                      levels=10, colors='white', alpha=0.5, linewidths=0.5)
        
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_title('Field Magnitude (log scale)')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        # 4. Radial Profile (for single point charge or wire)
        ax = axes[1, 1]
        if charges and len(charges) == 1:
            # Single point charge radial profile
            q, pos = charges[0]
            distances = np.linspace(0.1, np.max(np.abs(grid_x)), 100)
            analytical = np.abs(K_E * q / (distances**2))
            
            # Extract numerical values along x-axis
            center_idx = np.argmin(np.abs(grid_x[0, :] - pos[0]))
            numerical = field_magnitude[:, center_idx]
            numerical_distances = np.abs(grid_x[:, center_idx] - pos[0])
            
            ax.plot(distances, analytical, 'b-', linewidth=2, 
                   label='Analytical: k|q|/r²')
            ax.plot(numerical_distances, numerical, 'ro', markersize=4,
                   label='Numerical', alpha=0.6)
            
            ax.set_xlabel('Distance from charge [m]')
            ax.set_ylabel('Field Magnitude [V/m]')
            ax.set_title('Radial Field Profile')
            ax.set_yscale('log')
            ax.set_xscale('log')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_accuracy_comparison(grid_x: np.ndarray, grid_y: np.ndarray,
                                numerical_field: np.ndarray,
                                analytical_field: np.ndarray,
                                title: str):
        """
        Plot comparison between numerical and analytical solutions.
        
        Parameters:
        -----------
        grid_x, grid_y : np.ndarray
            Meshgrid coordinates
        numerical_field : np.ndarray
            Numerically computed field magnitude
        analytical_field : np.ndarray
            Analytically computed field magnitude
        title : str
            Plot title
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f'Accuracy Analysis: {title}', fontsize=14)
        
        # 1. Numerical Solution
        ax = axes[0]
        contour1 = ax.contourf(grid_x, grid_y, numerical_field, 
                              levels=20, cmap='plasma')
        plt.colorbar(contour1, ax=ax, label='Field Magnitude')
        ax.set_title('Numerical Solution')
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        # 2. Analytical Solution
        ax = axes[1]
        contour2 = ax.contourf(grid_x, grid_y, analytical_field, 
                              levels=20, cmap='plasma')
        plt.colorbar(contour2, ax=ax, label='Field Magnitude')
        ax.set_title('Analytical Solution')
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        # 3. Relative Error
        ax = axes[2]
        # Avoid division by zero
        mask = analytical_field > 1e-10
        relative_error = np.zeros_like(numerical_field)
        relative_error[mask] = np.abs((numerical_field[mask] - analytical_field[mask]) 
                                     / analytical_field[mask])
        
        error_contour = ax.contourf(grid_x, grid_y, np.log10(relative_error + 1e-10), 
                                   levels=20, cmap='RdYlBu_r')
        plt.colorbar(error_contour, ax=ax, label='log10(Relative Error)')
        ax.set_title('Relative Error (log scale)')
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        # Calculate and display statistics
        valid_mask = analytical_field > np.percentile(analytical_field, 10)
        if np.any(valid_mask):
            mean_error = np.mean(relative_error[valid_mask])
            max_error = np.max(relative_error[valid_mask])
            ax.text(0.05, 0.95, f'Mean Error: {mean_error:.2e}\nMax Error: {max_error:.2e}',
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.show()

class NumericalAccuracyAnalyzer:
    """Analyze numerical accuracy by comparing with analytical solutions"""
    
    @staticmethod
    def analyze_point_charge():
        """
        Compare numerical vs analytical electric field for a point charge.
        """
        print("="*60)
        print("NUMERICAL ACCURACY ANALYSIS: POINT CHARGE")
        print("="*60)
        
        # Setup grid
        x = np.linspace(-2, 2, 50)
        y = np.linspace(-2, 2, 50)
        grid_x, grid_y = np.meshgrid(x, y)
        
        # Parameters
        q = 1e-9  # 1 nC
        charge_pos = np.array([0, 0])
        
        # Numerical solution
        start_time = time.time()
        Ex_num, Ey_num = ElectricFieldSimulator.point_charge_field(
            q, charge_pos, grid_x, grid_y)
        E_mag_num = np.sqrt(Ex_num**2 + Ey_num**2)
        num_time = time.time() - start_time
        
        # Analytical solution
        start_time = time.time()
        dx = grid_x - charge_pos[0]
        dy = grid_y - charge_pos[1]
        r = np.sqrt(dx**2 + dy**2)
        r = np.where(r < 1e-10, np.inf, r)
        E_mag_analytical = np.abs(K_E * q / (r**2))
        analytical_time = time.time() - start_time
        
        # Calculate errors
        mask = E_mag_analytical > 1e-10
        relative_error = np.zeros_like(E_mag_num)
        relative_error[mask] = np.abs((E_mag_num[mask] - E_mag_analytical[mask]) 
                                     / E_mag_analytical[mask])
        
        # Statistics
        mean_error = np.mean(relative_error[mask])
        max_error = np.max(relative_error[mask])
        
        print(f"Charge: {q:.2e} C")
        print(f"Grid resolution: {len(x)}×{len(y)} points")
        print(f"Numerical computation time: {num_time:.4f} s")
        print(f"Analytical computation time: {analytical_time:.4f} s")
        print(f"Mean relative error: {mean_error:.2e}")
        print(f"Maximum relative error: {max_error:.2e}")
        print(f"Speedup (analytical/numerical): {analytical_time/num_time:.2f}x")
        print()
        
        # Plot comparison
        VisualizationEngine.plot_accuracy_comparison(
            grid_x, grid_y, E_mag_num, E_mag_analytical,
            "Single Point Charge Field"
        )
        
        return mean_error, max_error
    
    @staticmethod
    def analyze_infinite_wire_approximation():
        """
        Compare finite wire numerical solution with infinite wire analytical solution.
        For points near the wire center, finite wire approximates infinite wire.
        """
        print("="*60)
        print("NUMERICAL ACCURACY ANALYSIS: STRAIGHT WIRE")
        print("="*60)
        
        # Setup grid (restricted to region near wire center)
        x = np.linspace(-0.5, 0.5, 40)
        y = np.linspace(-0.5, 0.5, 40)
        grid_x, grid_y = np.meshgrid(x, y)
        
        # Parameters
        I = 1.0  # 1 A
        wire_length = 10.0  # Long wire approximates infinite wire
        wire_pos = np.array([0, 0])
        
        # Numerical solution (finite wire)
        start_time = time.time()
        Bx_num, By_num = MagneticFieldSimulator.straight_wire_field(
            I, wire_length, grid_x, grid_y,
            wire_position=wire_pos, wire_orientation='vertical'
        )
        B_mag_num = np.sqrt(Bx_num**2 + By_num**2)
        num_time = time.time() - start_time
        
        # Analytical solution for infinite wire: B = μ₀I/(2πr)
        start_time = time.time()
        r = np.abs(grid_x - wire_pos[0])  # Distance from wire
        r = np.where(r < 1e-10, np.inf, r)
        B_mag_analytical = MU_0 * I / (2 * np.pi * r)
        analytical_time = time.time() - start_time
        
        # Calculate errors (only at points not too close to wire ends)
        y_positions = grid_y[:, 0]
        valid_mask = (np.abs(y_positions[:, np.newaxis]) < wire_length/4) & (r > 0.05)
        
        relative_error = np.zeros_like(B_mag_num)
        relative_error[valid_mask] = np.abs((B_mag_num[valid_mask] - B_mag_analytical[valid_mask]) 
                                           / B_mag_analytical[valid_mask])
        
        # Statistics
        if np.any(valid_mask):
            mean_error = np.mean(relative_error[valid_mask])
            max_error = np.max(relative_error[valid_mask])
        else:
            mean_error = max_error = np.nan
        
        print(f"Current: {I:.2f} A")
        print(f"Wire length: {wire_length:.2f} m (finite)")
        print(f"Grid resolution: {len(x)}×{len(y)} points")
        print(f"Numerical computation time: {num_time:.4f} s")
        print(f"Analytical computation time: {analytical_time:.4f} s")
        print(f"Mean relative error (near center): {mean_error:.2e}")
        print(f"Maximum relative error (near center): {max_error:.2e}")
        print("\nNote: Error increases near wire ends (expected deviation from infinite wire)")
        print()
        
        # For visualization, plot both solutions
        VisualizationEngine.plot_accuracy_comparison(
            grid_x, grid_y, B_mag_num, B_mag_analytical,
            "Straight Wire Magnetic Field (vs Infinite Wire Approximation)"
        )
        
        return mean_error, max_error

def main():
    """
    Main demonstration function for the electromagnetism simulator.
    """
    print("="*70)
    print("COMPUTATIONAL ELECTROMAGNETISM SIMULATOR")
    print("AP Physics C: Electricity & Magnetism Alignment")
    print("="*70)
    print("\nThis simulator demonstrates key concepts from AP Physics C:")
    print("1. Electric fields from charges using Coulomb's Law")
    print("2. Magnetic fields from currents using Biot-Savart Law")
    print("3. Numerical accuracy verification")
    print("="*70)
    
    # Create coordinate grid
    print("\nSetting up simulation grid...")
    x = np.linspace(-3, 3, 60)
    y = np.linspace(-3, 3, 60)
    grid_x, grid_y = np.meshgrid(x, y)
    
    # Part 1: Electric Field Demonstrations
    print("\n" + "="*70)
    print("PART 1: ELECTRIC FIELDS")
    print("="*70)
    
    # 1.1 Single point charge
    print("\n1. Single Point Charge (Positive)")
    q1 = 1e-9  # 1 nC
    pos1 = np.array([0, 0])
    Ex1, Ey1 = ElectricFieldSimulator.point_charge_field(q1, pos1, grid_x, grid_y)
    VisualizationEngine.plot_vector_field(
        grid_x, grid_y, Ex1, Ey1,
        "Single Positive Point Charge",
        field_type='electric',
        charges=[(q1, pos1)]
    )
    
    # 1.2 Multiple charges
    print("\n2. Multiple Point Charges")
    charges = [
        (2e-9, np.array([-1, 0])),   # +2 nC at (-1, 0)
        (-2e-9, np.array([1, 0])),   # -2 nC at (1, 0)
        (1e-9, np.array([0, 1.5]))   # +1 nC at (0, 1.5)
    ]
    Ex_multi, Ey_multi = ElectricFieldSimulator.multiple_charges_field(
        charges, grid_x, grid_y)
    VisualizationEngine.plot_vector_field(
        grid_x, grid_y, Ex_multi, Ey_multi,
        "Multiple Point Charges",
        field_type='electric',
        charges=charges
    )
    
    # 1.3 Electric dipole
    print("\n3. Electric Dipole")
    dipole_q = 2e-9  # 2 nC per charge
    dipole_separation = 1.0  # 1 m separation
    Ex_dipole, Ey_dipole = ElectricFieldSimulator.dipole_field(
        dipole_q, dipole_separation, grid_x, grid_y, orientation='horizontal')
    
    dipole_charges = [
        (dipole_q, np.array([-dipole_separation/2, 0])),
        (-dipole_q, np.array([dipole_separation/2, 0]))
    ]
    
    VisualizationEngine.plot_vector_field(
        grid_x, grid_y, Ex_dipole, Ey_dipole,
        f"Electric Dipole (q={dipole_q:.1e}C, d={dipole_separation}m)",
        field_type='electric',
        charges=dipole_charges
    )
    
    # Part 2: Magnetic Field Demonstrations
    print("\n" + "="*70)
    print("PART 2: MAGNETIC FIELDS")
    print("="*70)
    
    # 2.1 Straight current-carrying wire
    print("\n1. Straight Current-Carrying Wire")
    I_wire = 2.0  # 2 A
    wire_length = 4.0  # 4 m long
    Bx_wire, By_wire = MagneticFieldSimulator.straight_wire_field(
        I_wire, wire_length, grid_x, grid_y,
        wire_orientation='vertical'
    )
    
    VisualizationEngine.plot_vector_field(
        grid_x, grid_y, Bx_wire, By_wire,
        f"Straight Wire (I={I_wire}A, L={wire_length}m)",
        field_type='magnetic',
        current_elements=[{
            'type': 'wire',
            'orientation': 'vertical',
            'length': wire_length,
            'position': np.array([0, 0])
        }],
        streamlines=False  # Streamlines less meaningful for magnetic fields
    )
    
    # 2.2 Circular current loop
    print("\n2. Circular Current Loop")
    I_loop = 3.0  # 3 A
    loop_radius = 1.0  # 1 m radius
    Bx_loop, By_loop = MagneticFieldSimulator.circular_loop_field(
        I_loop, loop_radius, grid_x, grid_y
    )
    
    VisualizationEngine.plot_vector_field(
        grid_x, grid_y, Bx_loop, By_loop,
        f"Circular Current Loop (I={I_loop}A, R={loop_radius}m)",
        field_type='magnetic',
        current_elements=[{
            'type': 'loop',
            'center': np.array([0, 0]),
            'radius': loop_radius
        }],
        streamlines=False
    )
    
    # Part 3: Numerical Accuracy Analysis
    print("\n" + "="*70)
    print("PART 3: NUMERICAL ACCURACY VERIFICATION")
    print("="*70)
    print("\nComparing numerical simulations with analytical solutions...")
    
    # Run accuracy analyses
    charge_error = NumericalAccuracyAnalyzer.analyze_point_charge()
    wire_error = NumericalAccuracyAnalyzer.analyze_infinite_wire_approximation()
    
    print("\n" + "="*70)
    print("SUMMARY OF NUMERICAL ACCURACY")
    print("="*70)
    print(f"Point Charge Simulation:")
    print(f"  Mean relative error: {charge_error[0]:.2e}")
    print(f"  Max relative error: {charge_error[1]:.2e}")
    print(f"\nStraight Wire Simulation (vs infinite wire approximation):")
    print(f"  Mean relative error near center: {wire_error[0]:.2e}")
    print(f"  Max relative error near center: {wire_error[1]:.2e}")
    
    # Part 4: Interactive Exploration Suggestions
    print("\n" + "="*70)
    print("FURTHER EXPLORATION SUGGESTIONS")
    print("="*70)
    print("\nTry modifying these parameters in the code:")
    print("1. Change charge magnitudes and positions")
    print("2. Add more charges to create complex field patterns")
    print("3. Adjust current values and wire/loop geometries")
    print("4. Increase grid resolution for higher accuracy")
    print("5. Add time-varying currents for electromagnetic induction")
    
    print("\n" + "="*70)
    print("SIMULATION COMPLETE")
    print("="*70)

# ============================================================================
# EXTENSION POINTS FOR FUTURE DEVELOPMENT
# ============================================================================
"""
FUTURE EXTENSIONS:

1. ELECTROMAGNETIC WAVES:
   - Implement time-dependent Maxwell's equations
   - Add sinusoidal current sources for AC fields
   - Visualize propagating EM waves

2. FINITE-DIFFERENCE TIME-DOMAIN (FDTD) METHOD:
   # Extension: Implement FDTD for full-wave simulations
   def fdtd_update(E, H, source, dt, dx, dy):
       # Update electric field
       E += dt/eps * (curl(H) - sigma * E - source)
       # Update magnetic field
       H -= dt/mu * curl(E)
       return E, H

3. MATERIAL PROPERTIES:
   - Add dielectric constants (ε_r) for different materials
   - Include magnetic permeability (μ_r)
   - Implement boundary conditions at material interfaces

4. ADVANCED VISUALIZATION:
   - 3D field visualization using Mayavi or Plotly
   - Animated time evolution
   - Interactive parameter sliders

5. CHARGE AND CURRENT DISTRIBUTIONS:
   - Continuous charge distributions (line, surface, volume)
   - Solenoids and toroids
   - Helmholtz coils for uniform magnetic fields

6. RELATIVISTIC EFFECTS:
   - Fields of moving charges (Liénard–Wiechert potentials)
   - Lorentz transformation of fields

7. ANTENNA THEORY:
   - Dipole antenna radiation patterns
   - Near-field vs far-field regions
   - Radiation resistance calculation

8. COMPUTATIONAL OPTIMIZATIONS:
   - Fast Multipole Method (FMM) for O(N) scaling
   - GPU acceleration using CUDA or OpenCL
   - Adaptive mesh refinement

9. INTERACTIVE APPLICATION:
   - GUI for parameter adjustment
   - Real-time field visualization
   - Educational quiz mode
"""

if __name__ == "__main__":
    # Run the complete demonstration
    main()