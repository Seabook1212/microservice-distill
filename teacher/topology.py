"""Optional TrainTicket dependency prior for message passing."""

import torch

# https://github.com/BEbillionaireUSD/Eadro/blob/main/codes/preprocess/util.py
TT_DEPENDENCIES = {
    'preserve': ('seat', 'security', 'food', 'order', 'ticketinfo', 'travel',
                 'contacts', 'notification', 'user', 'station'),
    'seat': ('order', 'config', 'travel'),
    'cancel': ('inside-payment', 'order-other', 'order'),
    'security': ('order', 'order-other'),
    'food': ('travel', 'food-map', 'station'),
    'travel': ('order', 'ticketinfo', 'train', 'route'),
    'inside-payment': ('payment',),
    'ticketinfo': ('basic',),
    'basic': ('route', 'price', 'train', 'station'),
    'order-other': ('station',),
    'order': ('station', 'assurance'),
    'auth': ('verification-code',),
}


class TTTopology:
    def __init__(self, services, bidirectional):
        ids = {name: i for i, name in enumerate(services)}
        pairs = [
            (ids[f'ts-{src}-service'], ids[f'ts-{dst}-service'])
            for src, destinations in TT_DEPENDENCIES.items()
            for dst in destinations
        ]
        self.edges = torch.tensor(pairs, dtype=torch.long).t().contiguous()
        self.bidirectional = bidirectional
        self.num_services = len(services)

    def __call__(self, graph):
        observed = torch.zeros((self.num_services, self.num_services), dtype=torch.bool)
        observed[tuple(graph.original_edge_index)] = True
        missing = self.edges[:, ~observed[tuple(self.edges)]]
        static_attrs = graph.edge_attr.new_zeros((missing.shape[1], graph.edge_attr.shape[1] + 1))
        static_attrs[:, -2:] = 1  # Forward direction and static-edge indicator.
        if self.bidirectional:
            reverse = static_attrs.clone()
            reverse[:, -2] = -1
            missing = torch.cat((missing, missing.flip(0)), dim=1)
            static_attrs = torch.cat((static_attrs, reverse))
        dynamic_attrs = torch.cat(
            (graph.edge_attr, graph.edge_attr.new_zeros((graph.edge_attr.shape[0], 1))), dim=1
        )
        graph.edge_index = torch.cat((graph.edge_index, missing), dim=1)
        graph.edge_attr = torch.cat((dynamic_attrs, static_attrs))
        if hasattr(graph, 'edge_sequence_id'):
            graph.edge_sequence_id = torch.cat((
                graph.edge_sequence_id, graph.edge_sequence_id.new_full((missing.size(1),), -1)
            ))
        return graph
