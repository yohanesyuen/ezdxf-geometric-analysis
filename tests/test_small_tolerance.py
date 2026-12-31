from ezdxf_geometric_analysis.topology import build_adjacency_graph, cluster_nodes


def test_short_segment_survives_at_small_tolerance():
    layers = {"A": {"lines": [{"start": [0, 0], "end": [0.004, 0]}]}}
    nodes, ids = cluster_nodes(layers, tolerance=0.001)
    assert len(nodes) == 2
    assert nodes[0] != nodes[1]
    adjacency, edges = build_adjacency_graph(layers, ids, len(nodes))
    assert adjacency == [[1], [0]]
    assert len(edges) == 1
    assert len(cluster_nodes(layers, tolerance=0.01)[0]) == 1
