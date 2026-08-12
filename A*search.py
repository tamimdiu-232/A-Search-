
import heapq
import math

def astar_graph(graph, start, goal, heuristic_fn):

    open_list = [(0 + heuristic_fn(start, goal), 0, start)]  # (f, g, node)
    came_from = {}
    g_score = {start: 0}
    visited = set()

    while open_list:
        f, g, current = heapq.heappop(open_list)

        if current == goal:
            return reconstruct_path(came_from, current), g

        if current in visited:
            continue
        visited.add(current)

        for neighbor, cost in graph.get(current, []):
            tentative_g = g + cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = tentative_g
                came_from[neighbor] = current
                f_score = tentative_g + heuristic_fn(neighbor, goal)
                heapq.heappush(open_list, (f_score, tentative_g, neighbor))

    return None, float("inf")


def reconstruct_path(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    return path[::-1]


# 2) WEIGHTED-TERRAIN GRID A*

def heuristic(a, b):

    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar_weighted_grid(grid, start, goal, allow_diagonal=False):

    rows, cols = len(grid), len(grid[0])

    if allow_diagonal:
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (-1, 1), (1, -1), (1, 1)]
    else:
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    open_list = [(heuristic(start, goal), 0, start)]  # (f, g, pos)
    came_from = {}
    g_score = {start: 0}
    visited = set()

    while open_list:
        f, g, current = heapq.heappop(open_list)

        if current == goal:
            return reconstruct_path(came_from, current), g

        if current in visited:
            continue
        visited.add(current)

        for dx, dy in directions:
            neighbor = (current[0] + dx, current[1] + dy)

            if not (0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols):
                continue

            cell_cost = grid[neighbor[0]][neighbor[1]]
            if cell_cost == float("inf"):
                continue  # impassable

            step_base = math.sqrt(2) if dx != 0 and dy != 0 else 1
            move_cost = step_base * cell_cost

            tentative_g = g + move_cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = tentative_g
                came_from[neighbor] = current
                f_score = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_list, (f_score, tentative_g, neighbor))

    return None, float("inf")



if __name__ == "__main__":
    print("Graph A* ")
    # Example: simple road network with straight-line coordinates for heuristic
    coords = {
        "A": (0, 0), "B": (1, 2), "C": (2, 0),
        "D": (3, 3), "E": (5, 5),
    }
    graph = {
        "A": [("B", 4), ("C", 2)],
        "B": [("D", 5)],
        "C": [("B", 1), ("D", 8)],
        "D": [("E", 3)],
        "E": [],
    }

    def euclid(n1, n2):
        (x1, y1), (x2, y2) = coords[n1], coords[n2]
        return math.hypot(x1 - x2, y1 - y2)

    path, cost = astar_graph(graph, "A", "E", euclid)
    print(f"Path: {path}, \nCost: {cost}")

    print("\nWeighted-Grid A*")
    INF = float("inf")
    grid = [
        [1, 1, 1, 5, 1],
        [1, INF, 1, 5, 1],
        [1, 1, 1, INF, 1],
        [3, INF, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    start, goal = (0, 0), (4, 4)
    path, cost = astar_weighted_grid(grid, start, goal, allow_diagonal=False)
    print(f"Path: {path}")
    print(f"Total cost: {cost}")
