import random
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. Среда: 4 стакана с компотом
# ==========================================
class CompoteEnv:
    def __init__(self, n_glasses=4, target=2, capacity=4, max_steps=20):
        self.n_glasses = n_glasses
        self.target = target
        self.capacity = capacity
        self.total_volume = n_glasses * target
        self.max_steps = max_steps

        self.state = None
        self.steps = 0
        self._actions_cache = {}
        self.all_start_states = self._generate_start_states()

    def _generate_start_states(self):
        """Генерирует все возможные неравномерные начальные распределения."""
        states = []
        goal = (self.target,) * self.n_glasses
        for a in range(self.capacity + 1):
            for b in range(self.capacity + 1):
                for c in range(self.capacity + 1):
                    d = self.total_volume - a - b - c
                    if 0 <= d <= self.capacity:
                        st = (a, b, c, d)
                        if st != goal:
                            states.append(st)
        return states

    def reset(self, state=None):
        self.state = state if state is not None else random.choice(self.all_start_states)
        self.steps = 0
        return self.state

    def get_valid_actions(self, state):
        """
        Возвращает список допустимых дискретных действий.
        Действие = (индекс_поднятого_стакана, (сколько_налили_в_0, _в_1, _в_2, _в_3)).
        За одно поднятие можно разлить сразу в несколько стаканов.
        """
        if state in self._actions_cache:
            return self._actions_cache[state]

        actions = []
        for src in range(self.n_glasses):
            vol = state[src]
            if vol == 0:
                continue

            others = [i for i in range(self.n_glasses) if i != src]
            free_space = [self.capacity - state[i] for i in others]

            for d0 in range(min(vol, free_space[0]) + 1):
                for d1 in range(min(vol - d0, free_space[1]) + 1):
                    for d2 in range(min(vol - d0 - d1, free_space[2]) + 1):
                        if d0 + d1 + d2 == 0:
                            continue  # не считаем бесполезное поднятие без переливания
                        pour = [0] * self.n_glasses
                        pour[others[0]] = d0
                        pour[others[1]] = d1
                        pour[others[2]] = d2
                        actions.append((src, tuple(pour)))

        self._actions_cache[state] = actions
        return actions

    def step(self, action):
        src, pour = action
        new_state = list(self.state)
        new_state[src] -= sum(pour)
        for i in range(self.n_glasses):
            new_state[i] += pour[i]

        self.state = tuple(new_state)
        self.steps += 1

        reward = -1  # подняли стакан -> -1
        terminated = all(v == self.target for v in self.state)
        truncated = self.steps >= self.max_steps
        return self.state, reward, terminated, truncated


# ==========================================
# 2. Вспомогательная функция выбора действия
# ==========================================
def choose_action(Q, state, valid_actions, epsilon):
    if random.random() < epsilon:
        return random.choice(valid_actions)
    q_values = [Q[(state, a)] for a in valid_actions]
    max_q = max(q_values)
    best_actions = [a for a, q in zip(valid_actions, q_values) if q == max_q]
    return random.choice(best_actions)


# ==========================================
# 3. Метод 1: Q-Learning (off-policy)
# ==========================================
def train_q_learning(env, episodes=6000, alpha=0.2, gamma=0.95,
                     eps_start=1.0, eps_end=0.05, eps_decay=0.9997):
    Q = defaultdict(float)
    rewards_history = []
    epsilon = eps_start

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0

        while True:
            valid_actions = env.get_valid_actions(state)
            action = choose_action(Q, state, valid_actions, epsilon)
            next_state, reward, terminated, truncated = env.step(action)
            total_reward += reward

            if terminated:
                next_q = 0.0
            else:
                next_actions = env.get_valid_actions(next_state)
                next_q = max(Q[(next_state, a)] for a in next_actions)

            Q[(state, action)] += alpha * (reward + gamma * next_q - Q[(state, action)])
            state = next_state

            if terminated or truncated:
                break

        epsilon = max(eps_end, epsilon * eps_decay)
        rewards_history.append(total_reward)

    return Q, rewards_history


# ==========================================
# 4. Метод 2: SARSA (on-policy)
# ==========================================
def train_sarsa(env, episodes=6000, alpha=0.2, gamma=0.95,
                eps_start=1.0, eps_end=0.05, eps_decay=0.9997):
    Q = defaultdict(float)
    rewards_history = []
    epsilon = eps_start

    for _ in range(episodes):
        state = env.reset()
        valid_actions = env.get_valid_actions(state)
        action = choose_action(Q, state, valid_actions, epsilon)
        total_reward = 0

        while True:
            next_state, reward, terminated, truncated = env.step(action)
            total_reward += reward

            if terminated:
                next_q = 0.0
                next_action = None
            else:
                next_actions = env.get_valid_actions(next_state)
                next_action = choose_action(Q, next_state, next_actions, epsilon)
                next_q = Q[(next_state, next_action)]

            Q[(state, action)] += alpha * (reward + gamma * next_q - Q[(state, action)])
            state = next_state
            action = next_action

            if terminated or truncated:
                break

        epsilon = max(eps_end, epsilon * eps_decay)
        rewards_history.append(total_reward)

    return Q, rewards_history


# ==========================================
# 5. Тестирование и визуализация
# ==========================================
def test_agent(env, Q, start_state, name="Агент"):
    state = env.reset(state=start_state)
    print(f"\n--- {name} | Старт: {state} ---")
    for step in range(1, env.max_steps + 1):
        valid_actions = env.get_valid_actions(state)
        action = choose_action(Q, state, valid_actions, epsilon=0.0)
        src, pour = action
        next_state, reward, terminated, truncated = env.step(action)
        print(f"Шаг {step}: поднял стакан #{src}, разлил {pour} -> {next_state}")
        state = next_state
        if terminated:
            print(f"Готово за {step} поднятий!")
            return
    print("Не успел выровнять за лимит шагов.")


def moving_average(data, window=200):
    return np.convolve(data, np.ones(window) / window, mode='valid')


if __name__ == "__main__":
    random.seed(42)
    env = CompoteEnv(n_glasses=4, target=2, capacity=4, max_steps=20)

    episodes = 15000
    Q_qlearn, rewards_qlearn = train_q_learning(env, episodes=episodes)
    Q_sarsa, rewards_sarsa = train_sarsa(env, episodes=episodes)

    # Проверяем работу обученных агентов на паре примеров
    for start in [(4, 4, 0, 0), (4, 3, 1, 0), (4, 2, 1, 1)]:
        test_agent(env, Q_qlearn, start, "Q-Learning")
        test_agent(env, Q_sarsa, start, "SARSA")

    # Строим кривые обучения
    window = 200
    plt.figure(figsize=(10, 5))
    plt.plot(moving_average(rewards_qlearn, window), label="Q-Learning", linewidth=2)
    plt.plot(moving_average(rewards_sarsa, window), label="SARSA", linewidth=2)
    plt.title("Кривые обучения (средняя награда за эпизод)")
    plt.xlabel("Эпизод")
    plt.ylabel(f"Награда (скользящее среднее, окно={window})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()