import deepxde as dde
import numpy as np
import matplotlib.pyplot as plt
from geometry.init_geom import  init_geom

# Параметры задачи
L = 10.0  # Длина канала
H = 1.0   # Высота канала
Re = 5000 # Число Рейнольдса
iterations = 10000 # Число итераций 
num_domain=1000 # Число точек в области 
num_boundary=200 # Число точек на границе

# Создание геометрии
geom, geomtime = init_geom(H, L, 0.5)

def navier_stokes_2d(x, y):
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

# Граничны
def boundary_wall(x, on_boundary):
    return on_boundary and (np.isclose(x[1], -H/2) or np.isclose(x[1], H/2))

def boundary_inlet(x, on_boundary):
    return on_boundary and np.isclose(x[0], 0)

def boundary_outlet(x, on_boundary):
    return on_boundary and np.isclose(x[0], L)

# Функции для граничных условий
def func_wall_u(x):
    return np.zeros((len(x), 1))

def func_wall_v(x):
    return np.zeros((len(x), 1))

def func_inlet_u(x):
    y = x[:, 1:2]
    u = 1.5 * (1 - (2*y/H)**2)  # Параболический профиль
    return u

def func_inlet_v(x):
    return np.zeros((len(x), 1))

def func_inlet_p(x):
    return np.zeros((len(x), 1))

def func_outlet_p(x):
    return np.zeros((len(x), 1))

# Граничные условия для каждой компоненты
bc_wall_u = dde.icbc.DirichletBC(geomtime, func_wall_u, boundary_wall, component=0)
bc_wall_v = dde.icbc.DirichletBC(geomtime, func_wall_v, boundary_wall, component=1)

bc_inlet_u = dde.icbc.DirichletBC(geomtime, func_inlet_u, boundary_inlet, component=0)
bc_inlet_v = dde.icbc.DirichletBC(geomtime, func_inlet_v, boundary_inlet, component=1)
bc_inlet_p = dde.icbc.DirichletBC(geomtime, func_inlet_p, boundary_inlet, component=2)

bc_outlet_p = dde.icbc.DirichletBC(geomtime, func_outlet_p, boundary_outlet, component=2)

# начальные условия
def func_ic_u(x):
    return np.zeros((len(x), 1))

def func_ic_v(x):
    return np.zeros((len(x), 1))

def func_ic_p(x):
    return np.zeros((len(x), 1))

# Начальные условия для каждой компоненты
def on_initial(x, on_initial):
    return on_initial

ic_u = dde.icbc.IC(geomtime, func_ic_u, on_initial, component=0)
ic_v = dde.icbc.IC(geomtime, func_ic_v, on_initial, component=1)
ic_p = dde.icbc.IC(geomtime, func_ic_p, on_initial, component=2)

# Создание нейросети
def create_pinn_network():
    net = dde.nn.FNN([3] + [100] * 6 + [3], "tanh", "Glorot normal")
    return net

def solve_turbulent_flow():
    pde = navier_stokes_2d
    
    data = dde.data.TimePDE(
        geomtime,
        pde,
        [
            bc_wall_u, bc_wall_v,     # Граничные условия на стенках
            bc_inlet_u, bc_inlet_v, bc_inlet_p,  # Граничные условия на входе
            bc_outlet_p,              # Граничное условие на выходе
            ic_u, ic_v, ic_p          # Начальные условия для каждой компоненты
        ],
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=100,
        num_test=500
    )
    
    net = create_pinn_network()
    model = dde.Model(data, net)
    
    model.compile("adam", lr=1e-3)

    print("Начало обучения...")
    losshistory, train_state = model.train(
        iterations=iterations,
        display_every=1000
    )
    
    return model, losshistory, train_state

# Запуск
model, losshistory, train_state = solve_turbulent_flow()

# Визуализация
def plot_results(model):

    x = np.linspace(0, L, 100)
    y = np.linspace(-H/2, H/2, 50)
    t = 1.0 
    
    X, Y = np.meshgrid(x, y)
    points = np.vstack([X.flatten(), Y.flatten()]).T
    points_with_time = np.hstack([points, t * np.ones((points.shape[0], 1))])

    prediction = model.predict(points_with_time)
    u_pred = prediction[:, 0].reshape(X.shape)
    v_pred = prediction[:, 1].reshape(X.shape)
    p_pred = prediction[:, 2].reshape(X.shape)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
 
    im1 = axes[0, 0].contourf(X, Y, u_pred, levels=50, cmap='jet')
    axes[0, 0].set_title('Скорость u(x,y)')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('y')
    plt.colorbar(im1, ax=axes[0, 0])
 
    im2 = axes[0, 1].contourf(X, Y, v_pred, levels=50, cmap='jet')
    axes[0, 1].set_title('Скорость v(x,y)')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('y')
    plt.colorbar(im2, ax=axes[0, 1])
    
    im3 = axes[1, 0].contourf(X, Y, p_pred, levels=50, cmap='viridis')
    axes[1, 0].set_title('Давление p(x,y)')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('y')
    plt.colorbar(im3, ax=axes[1, 0])
    
    axes[1, 1].quiver(X[::2, ::2], Y[::2, ::2], 
                      u_pred[::2, ::2], v_pred[::2, ::2], 
                      scale=20, color='red')
    axes[1, 1].set_title('Векторное поле скорости')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel('y')
    
    plt.tight_layout()
    plt.show()

plot_results(model)
dde.utils.plot_loss_history(losshistory)
plt.show()