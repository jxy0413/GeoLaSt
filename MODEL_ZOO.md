# Model Zoo

Checkpoints are not bundled with the repository. Add download links after the
final public release is prepared.

| Model | Backbone | Task | Dataset | Checkpoint | Notes |
| --- | --- | --- | --- | --- | --- |
| GeoLaSt-B | BIT | BCD | LEVIR-CD | TBD | Main diagnostic model |
| GeoLaSt-B | LWGANet | BCD | LEVIR-CD | TBD | Stronger-backbone extension |
| GeoLaSt-S | SCanNet | SCD | SECOND/ST | TBD | Compact SCD extension |
| GeoLaSt-D | DisasterAdaptiveNet-style BDA backbone | BDA | xBD | TBD | Compact BDA extension |

Recommended checkpoint layout after download:

```text
checkpoints/
  geolast_b_bit/
  geolast_b_lwganet/
  geolast_s_scannet/
  geolast_d_xbd/
```

Do not commit checkpoint files to Git. Use GitHub Releases, cloud storage, or an
institutional data repository.
