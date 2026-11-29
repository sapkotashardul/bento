"""Render reviewable GCP commands and cleanup commands. Never execute them."""

from datetime import datetime, timezone
import ipaddress
import re


def render(config, images, deadline, controller_cidr):
    project, zone, prefix = config["project"], config["zone"], config["resource_prefix"]
    if not re.fullmatch(r"[a-z][a-z0-9-]{4,61}[a-z0-9]", project):
        raise ValueError("project")
    if not re.fullmatch(r"us-central1-[a-z]", zone):
        raise ValueError("pilot_zone")
    if not re.fullmatch(r"bento-[a-z0-9-]{4,16}", prefix):
        raise ValueError("resource_prefix")
    address = ipaddress.ip_network(controller_cidr, strict=True)
    if address.version != 4 or address.prefixlen != 32:
        raise ValueError("controller_ip_must_be_single_ipv4")
    expiry = datetime.fromisoformat(deadline.replace("Z", "+00:00"))
    delta = (expiry - datetime.now(timezone.utc)).total_seconds()
    if not 60 < delta <= 7200:
        raise ValueError("deadline_must_be_within_two_hours")
    if set(images) != {"builder", "ranker"}:
        raise ValueError("two_images_required")
    for image in images.values():
        if not re.fullmatch(
            r"us-central1-docker\.pkg\.dev/"
            + re.escape(project)
            + r"/[a-z0-9-]+/[a-z0-9-]+@sha256:[0-9a-f]{64}",
            image,
        ):
            raise ValueError("immutable_image_reference_required")
    gcloud = config.get("gcloud", "gcloud")
    track = config.get("gcloud_release_track", "ga")
    if track not in {"ga", "beta"}:
        raise ValueError("gcloud_release_track")
    region = "us-central1"
    network = prefix + "-net"
    subnet = prefix + "-subnet"
    repo = prefix + "-images"
    marker = "Bento isolated research pilot " + prefix
    commands = []
    identity = ["--account=" + config["account"]] if config.get("account") else []

    def add(name, args):
        commands.append(
            {"step": name, "argv": [gcloud, *args, "--project=" + project, *identity]}
        )

    add(
        "enable_attestation_api",
        ["services", "enable", "confidentialcomputing.googleapis.com"],
    )
    add(
        "create_image_repository",
        [
            "artifacts",
            "repositories",
            "create",
            repo,
            "--repository-format=docker",
            "--location=" + region,
            "--description=" + marker,
        ],
    )
    add(
        "create_network",
        [
            "compute",
            "networks",
            "create",
            network,
            "--subnet-mode=custom",
            "--description=" + marker,
        ],
    )
    add(
        "create_subnet",
        [
            "compute",
            "networks",
            "subnets",
            "create",
            subnet,
            "--network=" + network,
            "--region=" + region,
            "--range=10.224.0.0/28",
            "--description=" + marker,
        ],
    )
    accounts = {
        role: f"{prefix}-{role}@{project}.iam.gserviceaccount.com" for role in images
    }
    for role, account in accounts.items():
        add(
            "create_" + role + "_identity",
            [
                "iam",
                "service-accounts",
                "create",
                prefix + "-" + role,
                "--display-name=Bento " + role,
                "--description=" + marker,
            ],
        )
        add(
            "allow_" + role + "_attestation",
            [
                "projects",
                "add-iam-policy-binding",
                project,
                "--member=serviceAccount:" + account,
                "--role=roles/confidentialcomputing.workloadUser",
                "--condition=None",
            ],
        )
        add(
            "allow_" + role + "_image_read",
            [
                "artifacts",
                "repositories",
                "add-iam-policy-binding",
                repo,
                "--location=" + region,
                "--member=serviceAccount:" + account,
                "--role=roles/artifactregistry.reader",
            ],
        )
    targets = ",".join(accounts.values())
    add(
        "controller_firewall",
        [
            "compute",
            "firewall-rules",
            "create",
            prefix + "-controller",
            "--network=" + network,
            "--direction=INGRESS",
            "--allow=tcp:8080",
            "--source-ranges=" + controller_cidr,
            "--target-service-accounts=" + targets,
            "--description=" + marker,
        ],
    )
    add(
        "peer_firewall",
        [
            "compute",
            "firewall-rules",
            "create",
            prefix + "-peers",
            "--network=" + network,
            "--direction=INGRESS",
            "--allow=tcp:8080",
            "--source-service-accounts=" + targets,
            "--target-service-accounts=" + targets,
            "--description=" + marker,
        ],
    )
    create_index = len(commands)
    for role, image in images.items():
        metadata = "^~^" + "~".join(
            [
                "tee-image-reference=" + image,
                "tee-install-gpu-driver=true",
                "tee-restart-policy=Never",
                "tee-container-log-redirect=false",
                "tee-monitoring-memory-enable=false",
                "tee-dev-shm-size-kb=8388608",
                "tee-mount=type=tmpfs,source=tmpfs,destination=/run/bento,size=107374182400",
            ]
        )
        add(
            "create_" + role + "_vm",
            (["beta"] if track == "beta" else [])
            + [
                "compute",
                "instances",
                "create",
                prefix + "-" + role,
                "--zone=" + zone,
                "--machine-type=a3-highgpu-1g",
                "--provisioning-model=SPOT",
                "--confidential-compute-type=TDX",
                "--maintenance-policy=TERMINATE",
                "--no-restart-on-failure",
                "--shielded-secure-boot",
                "--image-project=confidential-space-images",
                "--image=confidential-space-261100",
                "--service-account=" + accounts[role],
                "--scopes=cloud-platform",
                "--boot-disk-size=200GB",
                "--boot-disk-type=pd-balanced",
                "--boot-disk-auto-delete",
                "--network=" + network,
                "--subnet=" + subnet,
                "--private-network-ip="
                + ("10.224.0.2" if role == "builder" else "10.224.0.3"),
                "--labels=bento-run=" + prefix + ",bento-role=" + role,
                "--termination-time=" + deadline,
                "--instance-termination-action=DELETE",
                "--metadata=" + metadata,
            ],
        )
    cleanup = []

    def delete(name, args):
        cleanup.append(
            {
                "step": name,
                "argv": [gcloud, *args, "--project=" + project, *identity, "--quiet"],
            }
        )

    delete(
        "delete_owned_vms",
        [
            "compute",
            "instances",
            "delete",
            *(prefix + "-" + r for r in images),
            "--zone=" + zone,
            "--delete-disks=all",
        ],
    )
    for role, account in accounts.items():
        delete(
            "remove_" + role + "_binding",
            [
                "projects",
                "remove-iam-policy-binding",
                project,
                "--member=serviceAccount:" + account,
                "--role=roles/confidentialcomputing.workloadUser",
                "--condition=None",
            ],
        )
        delete(
            "delete_" + role + "_identity",
            ["iam", "service-accounts", "delete", account],
        )
    delete(
        "delete_owned_firewalls",
        [
            "compute",
            "firewall-rules",
            "delete",
            prefix + "-controller",
            prefix + "-peers",
        ],
    )
    delete(
        "delete_owned_subnet",
        ["compute", "networks", "subnets", "delete", subnet, "--region=" + region],
    )
    delete("delete_owned_network", ["compute", "networks", "delete", network])
    delete(
        "delete_owned_registry",
        ["artifacts", "repositories", "delete", repo, "--location=" + region],
    )
    return {
        "status": "review_only_not_executed",
        "resource_prefix": prefix,
        "deadline": deadline,
        "commands_before_image_upload": commands[:create_index],
        "image_upload_step": "Push the approved local images, verify registry manifests/config digests, and pin these exact immutable references before creating VMs.",
        "vm_commands": commands[create_index:],
        "cleanup_commands": cleanup,
        "cleanup_precondition": "Verify resource ownership against this unique prefix, instance bento-run labels, and descriptions. Operate only on resources actually created by this run; skip already absent resources and verify inventory afterward.",
        "no_automatic_relaunch": True,
        "account_scope": "Explicit project on every command; no gcloud global configuration changes.",
    }
