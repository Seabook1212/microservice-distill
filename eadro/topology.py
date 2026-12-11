"""Fixed dependencies reported by the Eadro release."""

from teacher.topology import TT_DEPENDENCIES


SN_DEPENDENCIES = {
    'compose-post-service': (
        'compose-post-service', 'home-timeline-service', 'media-service', 'post-storage-service',
        'text-service', 'unique-id-service', 'user-service', 'user-timeline-service',
    ),
    'home-timeline-service': ('home-timeline-service', 'post-storage-service', 'social-graph-service'),
    'post-storage-service': ('post-storage-service',),
    'social-graph-service': ('social-graph-service', 'user-service'),
    'text-service': ('text-service', 'url-shorten-service', 'user-mention-service'),
    'user-service': ('user-service',),
    'user-timeline-service': ('user-timeline-service',),
    'nginx-web-server': (
        'compose-post-service', 'home-timeline-service', 'nginx-web-server',
        'social-graph-service', 'user-service',
    ),
}


def static_edges(app, services):
    ids = {name: i for i, name in enumerate(services)}
    if app == 'TT':
        dependencies = dict(TT_DEPENDENCIES)
        for service in ('preserve', 'seat', 'travel', 'ticketinfo', 'basic', 'order', 'auth'):
            dependencies[service] += (service,)
        dependencies['inside-payment'] += ('order',)
        named = [(f'ts-{a}-service', f'ts-{b}-service')
                 for a, neighbors in dependencies.items() for b in neighbors]
    else:
        named = [(a, b) for a, neighbors in SN_DEPENDENCIES.items() for b in neighbors]
    source, destination = zip(*[(ids[a], ids[b]) for a, b in named])
    return [list(source), list(destination)]
