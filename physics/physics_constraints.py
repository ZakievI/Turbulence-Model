import deepxde as dde
import numpy as np

def navier_stokes_2d(x, y, Re):
    """
    Система уравнений Навье-Стокса для 2D течения
    y = [u, v, p] где:
    u - скорость по x, v - скорость по y, p - давление
    """
    u, v, p = y[:, 0:1], y[:, 1:2], y[:, 2:3]
    
    # Производные скорости
    u_x = dde.grad.jacobian(y, x, i=0, j=0)
    u_y = dde.grad.jacobian(y, x, i=0, j=1)
    u_xx = dde.grad.hessian(y, x, component=0, i=0, j=0)
    u_yy = dde.grad.hessian(y, x, component=0, i=1, j=1)
    
    v_x = dde.grad.jacobian(y, x, i=1, j=0)
    v_y = dde.grad.jacobian(y, x, i=1, j=1)
    v_xx = dde.grad.hessian(y, x, component=1, i=0, j=0)
    v_yy = dde.grad.hessian(y, x, component=1, i=1, j=1)
    
    # Производные давления
    p_x = dde.grad.jacobian(y, x, i=2, j=0)
    p_y = dde.grad.jacobian(y, x, i=2, j=1)
    
    # Уравнение неразрывности
    continuity = u_x + v_y
    
    # Уравнения движения
    momentum_x = u * u_x + v * u_y + p_x - (1/Re) * (u_xx + u_yy)
    momentum_y = u * v_x + v * v_y + p_y - (1/Re) * (v_xx + v_yy)
    
    return [continuity, momentum_x, momentum_y]
