from forge.scalar import Value


def trace(root: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
    """-> (all nodes, all (parent, child) edges) reachable from root."""
    raise NotImplementedError


def draw(root: Value, path: str) -> None:
    """Writes a graph image showing each node's op, data and grad (use the graphviz package)."""
    raise NotImplementedError
