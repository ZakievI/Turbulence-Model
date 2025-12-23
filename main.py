import deepxde as dde 
import numpy as np
import torch
import matplotlib.pyplot as plt
from geometry.init_geom import  init_geom
import math

# Параметры задачи
L = 1.0  # Длина канала
H = 1.0   # Высота канала
Re = 5000 # Число Рейнольдса
iterations = 5000 # Число итераций 
num_domain=10000 # Число точек в области 
num_boundary=1000 # Число точек на границе  

# Создание геометрии
geom, geomtime = init_geom(H, L, 0.5)

def model_Spalarta_Almarasa(x, y):
    """
    Модель Спаларта-Алмараса для 2D течения
    y = [u, v, p, nu_tilde] где:
    u - скорость по x, v - скорость по y, p - давление, nu_tilde - турбулентная кинематическая вязкость
    """
    u, v, p, nu_tilde = y[:, 0:1], y[:, 1:2], y[:, 2:3], y[:, 3:4]
    
    # Константы модели
    cb1 = 0.1355
    sigma = 2.0/3.0
    cnu1 = 7.1
    cb2 = 0.622
    kappa = 0.42
    cw1 = cb1/kappa**2+(1+cb2)/sigma
    cw2 = 0.3
    cw3 = 2.0
    
    # Вязкости
    nu = 1/Re
    chi = nu_tilde / nu + 1e-8
    chi3 = chi ** 3
    fv1 = chi3 / (chi3 + cnu1 ** 3)
    nu_t = nu_tilde * fv1  # Турбулентная вязкость (неотрицательная)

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

    # Производные nu_tilde
    nu_tilde_x = dde.grad.jacobian(y, x, i=3, j=0)
    nu_tilde_y = dde.grad.jacobian(y, x, i=3, j=1)

    # Коэффициент (ν + ν_t)/σ
    coeff = (nu + nu_tilde) / sigma

    # Диффузионный поток: (ν + ν_t)/σ * ∇ν_t
    flux_x = coeff * nu_tilde_x
    flux_y = coeff * nu_tilde_y

    # Дивергенция потока: ∇·(flux)
    flux_x_x = dde.grad.jacobian(flux_x, x, j=0)  # ∂/∂x(flux_x)
    flux_y_y = dde.grad.jacobian(flux_y, x, j=1)  # ∂/∂y(flux_y)

    # Скорость деформации
    Omega_12 = 0.5 * (u_y - v_x)
    # Формула S = sqrt(2 * Omega_ij * Omega_ij)
    # Для 2D: 2 * (Omega_12^2 + Omega_21^2) = {Omega_21 = -Omega_12} = 2 * (2 * Omega_12^2) = 4 * Omega_12^2
    # S = sqrt(4 * Omega_12^2) = 2 * |Omega_12|
    S = 2 * torch.abs(Omega_12)
    
     
    y_coord = x[:, 1:2]
    d1 = torch.abs(y_coord)  # Расстояние до нижней стенки
    d2 = torch.abs(H - y_coord)  # Расстояние до верхней стенки
    d = torch.min(d1, d2)         # Минимальное расстояние до стенки
    
    epsilon = 1e-3
    d_safe = torch.max(d, torch.tensor(epsilon))
    fv2 = 1 - chi/(1 + chi * fv1)
    S_tilde = S + nu/(kappa * d_safe)**2 * fv2

    #-----------ручное ограничение--------
    S_tilde = torch.max(S_tilde, torch.tensor(1e-3))
    #-------------------------------------

    r = nu_tilde/(S_tilde * kappa**2 * d_safe**2)
    g = r + cw2 * (r**6 - r)
    fw1 = g * ((1+cw3**6)/(g + cw3**6))**(1/6)
    

    #-----------ручное ограничение--------
    fw1 = torch.min(fw1, torch.tensor(1e+3))
    #-------------------------------------

    # Уравнение Спаларта-Аллмараса
    destruction = cw1 * fw1 * (nu_tilde**2) / d_safe**2
    convection = u * nu_tilde_x + v * nu_tilde_y
    lin_diffusion = flux_x_x + flux_y_y
    nonlin_diffusion = cb2 * (nu_tilde_x**2 + nu_tilde_x**2)
    production = cb1 * S * nu_tilde
    
    sa_equation = convection - lin_diffusion - nonlin_diffusion - production + destruction
    
    # Уравнения Навье-Стокса
    continuity = u_x + v_y
    momentum_x = u * u_x + v * u_y + p_x - (nu + nu_t) * (u_xx + u_yy)
    momentum_y = u * v_x + v * v_y + p_y - (nu + nu_t) * (v_xx + v_yy)
    
    return [continuity, momentum_x, momentum_y, sa_equation]

# Граничные условия
def boundary_wall(x, on_boundary):
    return on_boundary and (np.isclose(x[1], 0) or np.isclose(x[1], H))

def boundary_inlet(x, on_boundary):
    return on_boundary and np.isclose(x[0], 0)

def boundary_outlet(x, on_boundary):
    return on_boundary and np.isclose(x[0], L)

# Функции для граничных условий
def func_wall_u(x):
    return np.zeros((len(x), 1))

def func_wall_v(x):
    return np.zeros((len(x), 1))

def func_wall_nu_tilde(x):
        return np.zeros((len(x), 1))

def func_inlet_u(x):
    y = x[:, 1:2]
    u = 1.5 * (1 - ((2*y-H)/H)**2)  # Параболический профиль
    return u

def func_inlet_v(x):
    return np.zeros((len(x), 1))

def func_inlet_p(x):
    return np.zeros((len(x), 1))

def func_inlet_nu_tilde(x):
    return 0.01 * np.ones((len(x), 1))

def func_outlet_p(x):
    return np.zeros((len(x), 1))


# Граничные условия для каждой компоненты
bc_wall_u = dde.icbc.DirichletBC(geom, func_wall_u, boundary_wall, component=0)
bc_wall_v = dde.icbc.DirichletBC(geom, func_wall_v, boundary_wall, component=1)
bc_wall_nu = dde.icbc.DirichletBC(geom, func_wall_nu_tilde, boundary_wall, component=3)

bc_inlet_u = dde.icbc.DirichletBC(geom, func_inlet_u, boundary_inlet, component=0)
bc_inlet_v = dde.icbc.DirichletBC(geom, func_inlet_v, boundary_inlet, component=1)
bc_inlet_p = dde.icbc.DirichletBC(geom, func_inlet_p, boundary_inlet, component=2)
bc_inlet_nu = dde.icbc.DirichletBC(geom, func_inlet_nu_tilde, boundary_inlet, component=3)

bc_outlet_p = dde.icbc.DirichletBC(geom, func_outlet_p, boundary_outlet, component=2)

def output_transform(x, y):
    u = y[:, 0:1]
    v = y[:, 1:2]
    p = y[:, 2:3]
    nu_tilde = y[:, 3:4]
    
    y_coord = x[:, 1:2]  # y ∈ [0,1]
    x_coord = x[:, 0:1]
    
    u_t = u * y_coord * (H - y_coord) / (H/2)**2   # satisfies u=0 at y=0, y=H
    
    v_t = v * y_coord * x_coord * (H - y_coord) * (L - x_coord) / (H/2)**2 / (L/2)**2 # satisfies v=0 at walls


    nu_tilde_t = nu_tilde * y_coord/L

    p_linear = 1.0 - x_coord / L
    p_t = p_linear + p * x_coord * (L - x_coord) / (L/2)**2

    return dde.backend.concat([u_t, v_t, p_t, nu_tilde_t], axis=1)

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

# Создание нейросети
def create_pinn_network():
    net = dde.nn.FNN([2] + [128] * 8 + [4], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    return net

def solve_turbulent_flow():
    pde = model_Spalarta_Almarasa
    
    data = dde.data.PDE(
        geom,
        pde,
        [
            bc_wall_u, bc_wall_v, bc_wall_nu,
            bc_inlet_u, bc_inlet_v, bc_inlet_p, bc_inlet_nu,
            bc_outlet_p
        
        ],
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_test=500
    )
    
    net = create_pinn_network()
    model = dde.Model(data, net)
    
    model.compile("adam", lr=1e-3)

    print("Начало обучения...")
    losshistory, train_state = model.train(
        iterations=iterations,
        display_every=1
    )
    
    return model, losshistory, train_state

# Запуск
model, losshistory, train_state = solve_turbulent_flow()

# Визуализация
def plot_results(model):

    x = np.linspace(0, L, 100)
    y = np.linspace(0, H, 50)
    
    X, Y = np.meshgrid(x, y)
    points = np.vstack([X.flatten(), Y.flatten()]).T
    # points_with_time = np.hstack([points, t * np.ones((points.shape[0], 1))])

    prediction = model.predict(points)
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